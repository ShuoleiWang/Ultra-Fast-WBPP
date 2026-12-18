"""Local, band-limited PSF coaddition on the ordinary integration grid.

For each tile let V = sum(w |P|²) / sum(w), with unit-flux transfer functions
P and w = 1 / sigma² in normalized image units. The output spectrum is

    [sum(w conj(P) D) / sum(w)] sqrt(V) (1 + eps²)/(V + eps²) G(f).

G is fixed, including at faint structures. Its DC response is one. D contains
sky-subtracted samples after restoring masked residuals to the ordinary master.
Interpolation, rejection and the final safety blend make the noise correlated.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import repeat
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from ..image_io.fits import CalibrationError, FitsFloatWriter, FitsFrame, atomic_publish_file, temporary_output
from ..platform import remove_file
from .integration import FrameExpression, _expression_rows, _open_expression_sources, evaluate_weight_grid_rows
from .proper_coaddition import (
    PSF_MINIMUM_STARS,
    STABLE_COADD_ALGORITHM_ID,
    ProperCoadditionParameters,
    ProperCoadditionResult,
    _background_sigma,
    _candidate_peaks,
    _centered_star_stamps,
    _guard_window,
    _half_max_fwhm,
    _ndimage,
    _padded_shape,
    _psf_star_indices,
    _scipy_fft,
    _sky_level,
    _unpack_accepted,
)

_TILE = 1024
_BLEND = 56
_RADIUS = 12
_EPS = 0.0015
FloatImage = NDArray[np.float32]
Box = tuple[int, int, int, int]


def _response(shape: tuple[int, int]) -> FloatImage:
    """Stable v1, radial frequency in cycles per registered pixel."""
    f = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])).astype(np.float32)
    u = (f / 0.185) ** 2
    v = (f / 0.105) ** 2
    gain = np.exp(-((f / 0.275) ** 6)) * (1 + 0.32 * u**2 * np.exp(2 - 2 * u))
    gain -= 0.075 * np.exp(-((f / 0.26) ** 6)) * v * np.exp(1 - v)
    return gain * (0.5 + 0.5 * np.cos(np.pi * np.clip((f - 0.265) / 0.105, 0, 1)))


def _axis(length: int) -> list[tuple[int, int]]:
    count = math.ceil(length / _TILE)
    return [
        (max(0, i * length // count - _BLEND), min(length, (i + 1) * length // count + _BLEND))
        for i in range(count)
    ]


def _boxes(shape: tuple[int, int]) -> list[Box]:
    return [(y, x, end_y, end_x) for y, end_y in _axis(shape[0]) for x, end_x in _axis(shape[1])]


def _fade(start: int, stop: int, length: int) -> FloatImage:
    weight = np.ones(stop - start, dtype=np.float32)
    size = 2 * _BLEND
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(size) + 0.5) / size)
    if start:
        weight[:size] = ramp
    if stop < length:
        weight[-size:] = ramp[::-1]
    return weight


def _ramp(x: NDArray[Any], inner: int, outer: int) -> FloatImage:
    t = np.clip((x - inner) / (outer - inner), 0, 1)
    return (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)


def _protection(
    master: FloatImage,
    missing: NDArray[np.bool_],
    crop: Box,
    scale: float,
    sky: float,
) -> FloatImage:
    """No sharpened cores, missing footprints or FFT edges. Scale is the input code range."""
    y, x, end_y, end_x = crop
    dy = np.arange(master.shape[0])
    dx = np.arange(master.shape[1])
    distance = np.minimum(np.minimum(dy - y, end_y - 1 - dy)[:, None], np.minimum(dx - x, end_x - 1 - dx))
    blend = _ramp(distance, 28, 64)
    del distance
    for seeds, lo, hi in (
        (missing, 0, 28),
        (master >= sky + 31000 / 65535 * scale, 66, 110),
        (master >= sky + 7500 / 65535 * scale, 25, 45),
    ):
        if np.any(seeds):
            np.minimum(blend, _ramp(_ndimage().distance_transform_edt(~seeds), lo, hi), out=blend)
    return blend


def working_set_bytes(shape: tuple[int, int], frames: int, taper: int, threads: int) -> int:
    """Conservative allowance including packed masks, the distance transform and FFT scratch."""
    sizes = [_padded_shape((b - y, r - x), taper) for y, x, b, r in _boxes(shape)]
    cells = sum(h * (w // 2 + 1) for h, w in sizes)
    pixels = math.prod(shape)
    masks = frames * shape[0] * ((shape[1] + 7) // 8)
    return (
        masks
        + 12 * cells
        + max(80 * pixels, 32 * pixels + 56 * max(h * w for h, w in sizes) * threads)
        + 16 * 1024**2
    )


def _anchors(master: FloatImage, sky: float, scale: float) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    sigma = _background_sigma(master)
    rows, cols, _ = _candidate_peaks(master - sky, sigma, _RADIUS)
    selected = _psf_star_indices(rows, cols, _RADIUS)
    selected = selected[master[rows[selected], cols[selected]] < sky + 0.7 * scale]
    if selected.size < PSF_MINIMUM_STARS:
        raise CalibrationError(
            "STABLE_PSF_UNMEASURED", "Stable needs at least eight isolated, unsaturated stars"
        )
    return rows[selected], cols[selected]


def _psfs(
    values: FloatImage,
    invalid: NDArray[np.bool_],
    positions: tuple[NDArray[np.int64], NDArray[np.int64]],
    sigma: float,
    scale: float,
    boxes: Sequence[Box],
) -> tuple[FloatImage, int]:
    rows, cols = positions
    peak = values[rows, cols]
    good = (~invalid[rows, cols]) & (peak > 10 * sigma) & (peak < 0.8 * scale)
    stamps = _centered_star_stamps(values, rows[good], cols[good], _RADIUS)
    if len(stamps) < PSF_MINIMUM_STARS:
        raise CalibrationError("STABLE_PSF_UNMEASURED", "too few usable stellar PSFs in a Light for Stable")
    ry, rx, patches = zip(*stamps)
    block = np.asarray(patches, dtype=np.float64)
    # Normalize before rejecting outliers so a bright blend cannot dominate a tile.
    errors = np.linalg.norm((block - np.median(block, axis=0)).reshape(len(stamps), -1), axis=1)
    median = np.median(errors)
    keep = errors <= median + 4 * 1.4826 * np.median(np.abs(errors - median))
    if keep.sum() < PSF_MINIMUM_STARS:
        raise CalibrationError(
            "STABLE_PSF_UNMEASURED", "too few consistent stellar PSFs in a Light for Stable"
        )
    centers = np.asarray([((y + b) / 2, (x + r) / 2) for y, x, b, r in boxes])
    d2 = (centers[:, 0, None] - np.asarray(ry)[keep]) ** 2 + (centers[:, 1, None] - np.asarray(rx)[keep]) ** 2
    weights = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / (2 * 770**2))
    weights /= weights.sum(axis=1, keepdims=True)
    psfs = np.einsum("ij,jkl->ikl", weights, block[keep])
    np.maximum(psfs, 0, out=psfs)
    psfs /= psfs.sum(axis=(1, 2), keepdims=True)
    return psfs.astype(np.float32), int(keep.sum())


@dataclass
class _Tile:
    box: Box
    shape: tuple[int, int]
    numerator: NDArray[np.complex64]
    power: FloatImage
    weight: float = 0.0

    @classmethod
    def empty(cls, box: Box, taper: int) -> _Tile:
        y, x, b, r = box
        shape = _padded_shape((b - y, r - x), taper)
        h, w = shape
        size = (h, w // 2 + 1)
        return cls(box, shape, np.zeros(size, np.complex64), np.zeros(size, np.float32))

    def add(self, values: FloatImage, psf: FloatImage, frame_sigma: float, taper: int) -> float:
        y, x, b, r = self.box
        patch = values[y:b, x:r]
        local = _background_sigma(patch, rows=64)
        sigma = 0.65 * local + 0.35 * frame_sigma if math.isfinite(local) and local > 0 else frame_sigma
        weight = 1 / sigma**2
        h, w = self.shape
        ny, nx = patch.shape
        padded = np.pad(patch, ((taper, h - ny - taper), (taper, w - nx - taper)), mode="reflect")
        padded *= _guard_window(h, ny, taper)[:, None]
        padded *= _guard_window(w, nx, taper)[None, :]
        fft = _scipy_fft()
        frame = fft.rfft2(padded, workers=1)
        padded.fill(0)
        for i in range(len(psf)):
            padded[(i - _RADIUS) % h, : _RADIUS + 1] = psf[i, _RADIUS:]
            padded[(i - _RADIUS) % h, -_RADIUS:] = psf[i, :_RADIUS]
        p = fft.rfft2(padded, workers=1)
        self.numerator += np.float32(weight) * p.conj() * frame
        self.power += np.float32(weight) * (p.real**2 + p.imag**2)
        self.weight += weight
        return sigma

    def finish(self, taper: int) -> tuple[FloatImage, float]:
        fft = _scipy_fft()
        v = self.power / np.float32(self.weight)
        gain = _response(self.shape)
        transfer = gain * np.sqrt(v) * (1 + _EPS**2) / (v + _EPS**2)
        result = fft.irfft2(self.numerator * (transfer / np.float32(self.weight)), s=self.shape, workers=1)
        impulse = fft.irfft2(transfer * v, s=self.shape, workers=1)
        size = 2 * _RADIUS + 1
        kernel = np.roll(impulse, (_RADIUS, _RADIUS), (0, 1))[:size, :size]
        y, x, b, r = self.box
        return result[taper : taper + b - y, taper : taper + r - x], _half_max_fwhm(kernel)


def _apply_regions(expr: FrameExpression, values: FloatImage, master: FloatImage) -> None:
    if not expr.weight_grid:
        return
    height, width = master.shape
    for start in range(0, height, 128):
        stop = min(height, start + 128)
        weight = evaluate_weight_grid_rows(
            expr.weight_grid, expr.weight_grid_x, expr.weight_grid_y, start, stop, width
        )
        block = values[start:stop]
        reference = master[start:stop]
        block[:] = reference + weight * (block - reference)


def stable_coadd_group(
    expressions: Sequence[FrameExpression],
    destination: Path,
    *,
    master_path: Path,
    shape: tuple[int, int],
    flux_scales: Sequence[float],
    accepted_bits: Sequence[NDArray[np.uint8]],
    metadata: Mapping[str, Any] | None,
    parameters: ProperCoadditionParameters,
    division_floor: float,
    max_memory_bytes: int,
    workers: int,
    durable: bool,
    crop: Box | None,
) -> ProperCoadditionResult:
    start = time.perf_counter()
    if destination.exists() or os.path.lexists(destination):
        raise CalibrationError("OUTPUT_EXISTS", "refusing to overwrite output", path=str(destination))
    height, width = shape
    crop = crop or (0, 0, height, width)
    y, x, b, r = crop
    if not (0 <= y < b <= height and 0 <= x < r <= width) or min(b - y, r - x) < 2 * _RADIUS + 1:
        raise CalibrationError("STABLE_GEOMETRY", "invalid or too small Stable crop")
    if any(v != 1 for v in flux_scales):
        raise CalibrationError("STABLE_FLUX_SCALE", "Stable requires normalized frames on a common unit scale")
    scale = (metadata or {}).get("OAFNSCL")
    if (
        not isinstance(scale, (int, float))
        or isinstance(scale, bool)
        or not math.isfinite(scale)
        or scale <= 0
    ):
        raise CalibrationError("STABLE_NUMERIC_DOMAIN", "Stable requires a known positive image scale")
    taper = parameters.apodization_pixels
    boxes = _boxes(shape)
    threads = max(1, min(workers, len(boxes)))
    while threads > 1 and working_set_bytes(shape, len(expressions), taper, threads) > max_memory_bytes:
        threads -= 1
    budget = working_set_bytes(shape, len(expressions), taper, threads)
    if budget > max_memory_bytes:
        raise CalibrationError(
            "PROPER_COADD_MEMORY",
            f"Stable needs about {budget} bytes for {height}x{width}, budget {max_memory_bytes}",
        )
    if any(t.shape != (height, (width + 7) // 8) or t.dtype != np.uint8 for t in accepted_bits):
        raise CalibrationError(
            "PROPER_COADD_REJECTION_UNAVAILABLE", "invalid packed rejection geometry for Stable"
        )
    frames = []
    timings = {"read": 0.0, "psf": 0.0, "fft": 0.0, "write": 0.0}
    replaced = 0
    temporary = temporary_output(destination)
    try:
        with ExitStack() as stack:
            sources = _open_expression_sources(stack, tuple(expressions))
            file = stack.enter_context(FitsFrame(master_path))
            if tuple(file.shape) != shape or any(tuple(f.shape) != shape for f in sources.values()):
                raise CalibrationError(
                    "PROPER_COADD_GEOMETRY", "Stable inputs must have exactly the master's shape"
                )
            master = file.read_rows(0, height)
            sky = _sky_level(master)
            if not math.isfinite(sky):
                raise CalibrationError("STABLE_NO_SKY", "no finite master sky")
            positions = _anchors(master, sky, scale)
            missing = ~np.isfinite(master)
            tiles = [_Tile.empty(box, taper) for box in boxes]
            pool = stack.enter_context(
                ThreadPoolExecutor(max_workers=threads, thread_name_prefix="ufwbpp-stable")
            )
            for i, expr in enumerate(expressions):
                tick = time.perf_counter()
                values = _expression_rows(expr, sources, 0, height, division_floor=division_floor)
                invalid = ~np.isfinite(values)
                missing |= invalid
                accepted = _unpack_accepted(accepted_bits[i], width)
                reject = ~accepted | invalid
                count = int(np.count_nonzero(reject & ~invalid))
                replaced += count
                values[reject] = master[reject]
                _apply_regions(expr, values, master)
                level = _sky_level(values)
                sigma = _background_sigma(values)
                if not math.isfinite(level) or not math.isfinite(sigma) or sigma <= 0:
                    raise CalibrationError(
                        "PROPER_COADD_NOISE_UNMEASURED", f"frame {i} has no measurable noise"
                    )
                values -= np.float32(level)
                np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                timings["read"] += time.perf_counter() - tick
                tick = time.perf_counter()
                psfs, nstars = _psfs(values, reject, positions, sigma, scale, boxes)
                timings["psf"] += time.perf_counter() - tick
                tick = time.perf_counter()

                # Each worker owns one accumulator. Complete the frame before advancing.
                sigmas = list(pool.map(_Tile.add, tiles, repeat(values), psfs, repeat(sigma), repeat(taper)))
                timings["fft"] += time.perf_counter() - tick
                frames.append(
                    dict(
                        index=i,
                        backgroundSigma=sigma,
                        backgroundLevel=level,
                        replacedSamples=count,
                        psfSource="measured-star-stack",
                        psfStars=nstars,
                        sigmaRange=[min(sigmas), max(sigmas)],
                    )
                )
                del values, accepted, invalid, reject
            # Restore the reference sky only once, after blending.
            tick = time.perf_counter()
            combined = np.zeros(shape, np.float32)
            norm = np.zeros(shape, np.float32)
            widths = []
            for tile in tiles:
                y, x, b, r = tile.box
                val, fwhm = tile.finish(taper)
                if not np.isfinite(val).all() or not math.isfinite(fwhm) or fwhm <= 0:
                    raise CalibrationError(
                        "STABLE_INVALID_RESULT", "invalid local PSF or reconstructed pixels"
                    )
                weight = _fade(y, b, height)[:, None] * _fade(x, r, width)[None, :]
                combined[y:b, x:r] += val * weight
                norm[y:b, x:r] += weight
                widths.append(fwhm)
            combined /= norm
            combined += np.float32(sky)
            flux_norm = float(np.median([math.sqrt(t.weight) for t in tiles]))
            padded = tuple(max(t.shape[k] for t in tiles) for k in (0, 1))
            del norm, tiles
            blend = _protection(master, missing, crop, scale, sky)
            top, left, bottom, right = crop
            interior = blend[top:bottom, left:right]
            if not np.any(interior > 0):
                raise CalibrationError("STABLE_NO_SUPPORT", "no unprotected overlap for Stable coaddition")
            combined -= master
            combined *= blend
            combined += master
            timings["fft"] += time.perf_counter() - tick
            tick = time.perf_counter()
            fwhm = float(np.median(widths))
            meta = {
                **(metadata or {}),
                "OAFPCOAD": STABLE_COADD_ALGORITHM_ID,
                "OAFPCFR": flux_norm,
                "OAFPCFWH": fwhm,
                "OAFPCSKY": sky,
                "OAFPCAPO": taper,
                "OAFPCREP": replaced,
                "OAFPCOUT": parameters.outlier_handling,
                "OAFNFRM": len(expressions),
            }
            with FitsFloatWriter(temporary, shape, meta, durable=durable) as writer:
                writer.write_rows(0, combined)
            digest = writer.sha256
            timings["write"] += time.perf_counter() - tick
        atomic_publish_file(temporary, destination)
    finally:
        remove_file(temporary)
    timings["total"] = time.perf_counter() - start
    return ProperCoadditionResult(
        output_path=str(destination),
        shape=shape,
        frame_count=len(expressions),
        flux_scale_norm=flux_norm,
        coadd_fwhm_pixels=fwhm,
        sky_added=sky,
        replaced_samples=replaced,
        floored_spectrum_fraction=0.0,
        frames=tuple(frames),
        timing_seconds=timings,
        working_set_bytes=budget,
        padded_shape=padded,
        output_sha256=digest,
        stable={
            "tileCount": len(boxes),
            "workers": threads,
            "psfFwhmRangePixels": [min(widths), max(widths)],
            "guardedFraction": float(np.mean(interior == 0)),
            "transitionFraction": float(np.mean((interior > 0) & (interior < 1))),
            "backend": "scipy-fft-cpu",
            "frequencyUnit": "cycles-per-pixel",
            "regularization": _EPS,
            "cutoff": 0.37,
            "inputGrid": "registered",
        },
    )
