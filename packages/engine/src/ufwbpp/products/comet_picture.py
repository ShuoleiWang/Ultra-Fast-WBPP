"""The finished comet picture from separated linear layers.

The comet layer (star-free) and the star layer of each filter are combined
linearly and shown through one global asinh curve on the brightest channel,
so every pixel keeps its channel ratios and no channel can pass the comet's
display ceiling. Every fitted value and the picture's own checks are returned
as the record.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
import warnings
from typing import Any, Mapping

from astropy.io import fits
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage
from scipy.optimize import brentq

from ..image_io.fits import CalibrationError, atomic_publish_file, temporary_output
from ..platform import remove_file
from .color import _write_png16

COLOUR_FILTERS = ("R", "G", "B")
SKY_LEVEL = 0.10
COMET_CEILING = 0.95
DISPLAY_NOISE = 0.016
BLOCK = 64
SURFACE_SIGMA_BLOCKS = 4.0
SIGMA_CHROMA_FACTOR = 3.0
SIGMA_HI_FACTOR = 0.32
SIGMA_LO_FACTOR = 1.0
SNR_HI = 24.0
SNR_LO = 4.0
STAR_SHARP_SNR = (3.0, 8.0)
CHROMA_SNR = (10.0, 40.0)
TAIL_STRUCTURE_GAIN = 1.5
TAIL_STRUCTURE_SCALES = (8.0, 40.0)
TAIL_STRUCTURE_SNR = (15.0, 50.0)
TAIL_STRUCTURE_FROM_HEAD = (250.0, 600.0)
TAIL_STRUCTURE_LIMIT = 1.6
FILL_COMET_SNR = (0.3, 0.8)  # comet level in units of the pixel noise; the smoothed sky is about a tenth of it
TAIL_RADII = (400, 800, 1600, 3000)
WHITE_BALANCE_SOURCES = 100
FILL_RING_FROM_RADIUS = 12.0
FILL_RING_SIGMA = 6.0
FILL_GUARD = 1.5
FILL_SIGMAS = (4.0, 10.0, 25.0, 60.0)
FILL_MINIMUM_WEIGHT = 0.25

Array = NDArray[np.float32]


def _fail(code: str, message: str) -> CalibrationError:
    return CalibrationError(f"COMET_PICTURE_{code}", message)


def _mad_std(values: NDArray[Any]) -> float:
    values = values[np.isfinite(values)]
    if values.size < 16:
        return float("nan")
    median = np.median(values)
    return float(1.4826 * np.median(np.abs(values - median)))


def _read_layer(path: Path) -> Array:
    try:
        with fits.open(path, memmap=False) as hdul:
            for hdu in hdul:
                if hdu.data is not None and hdu.data.ndim == 2:
                    return np.asarray(hdu.data, dtype=np.float32)
    except (OSError, ValueError) as error:
        raise _fail("LAYER_UNREADABLE", f"{Path(path).name}: {error}") from error
    raise _fail("LAYER_NOT_2D", f"{Path(path).name} holds no 2-D image")


def _blocks(image: Array, size: int) -> NDArray[np.float32]:
    ny, nx = image.shape[0] // size, image.shape[1] // size
    view = image[: ny * size, : nx * size].reshape(ny, size, nx, size)
    return view.transpose(0, 2, 1, 3).reshape(ny, nx, size * size)


def _block_medians(image: Array, exclude: NDArray[np.bool_], size: int = BLOCK) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    values = _blocks(image, size).copy()
    excluded = _blocks(exclude, size)
    values[excluded] = np.nan
    fraction = excluded.mean(axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        medians = np.nanmedian(values, axis=2)
    return medians.astype(np.float64), fraction


def _sky_design(x: NDArray[Any], y: NDArray[Any], shape: tuple[int, int]) -> NDArray[np.float64]:
    half_w, half_h = shape[1] / 2.0, shape[0] / 2.0
    scale = max(half_w, half_h)
    u = (np.asarray(x, np.float64) - half_w) / scale
    v = (np.asarray(y, np.float64) - half_h) / scale
    return np.stack([np.ones_like(u), u, v, u * u + v * v], axis=-1)


def _robust_fit(design: NDArray[np.float64], values: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.bool_], float]:
    keep = np.ones(values.size, bool)
    coef = np.zeros(design.shape[1])
    scatter = 0.0
    for _ in range(12):
        coef = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
        residual = values - design @ coef
        scatter = max(_mad_std(residual[keep]), 1e-9)
        new_keep = np.abs(residual) < 3.0 * scatter
        if np.array_equal(new_keep, keep) or new_keep.sum() < design.shape[1] + 2:
            break
        keep = new_keep
    return coef, keep, scatter


def _block_centres(shape: tuple[int, int], size: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ny, nx = shape[0] // size, shape[1] // size
    yc = (np.arange(ny) + 0.5) * size - 0.5
    xc = (np.arange(nx) + 0.5) * size - 0.5
    return np.meshgrid(xc, yc)


def _angle_diff(a: NDArray[Any] | float, b: float) -> NDArray[Any]:
    return np.abs((np.asarray(a) - b + 180.0) % 360.0 - 180.0)


def _comet_region(
    luminance: Array, exclude: NDArray[np.bool_], head: tuple[float, float]
) -> tuple[NDArray[np.bool_], dict[str, Any]]:
    """Block mask of the head disc and the tail, both found in the data."""

    shape = luminance.shape
    medians, fraction = _block_medians(luminance, exclude)
    bx, by = _block_centres(shape, BLOCK)
    usable = np.isfinite(medians) & (fraction < 0.5)
    design = _sky_design(bx, by, shape)
    coef, keep, scatter = _robust_fit(design[usable], medians[usable])
    residual = medians - design @ coef
    # a finer residual map (8-px block means, smoothed) gives the tail axis and the head extent
    fine = 8
    small_values = _blocks(np.where(exclude, np.nan, luminance).astype(np.float32), fine)
    counts = np.sum(np.isfinite(small_values), axis=2)
    small = np.where(counts > 0, np.nansum(small_values, axis=2) / np.maximum(counts, 1), np.nan)
    sx, sy = _block_centres(shape, fine)
    small = small - (_sky_design(sx, sy, shape) @ coef)
    small = np.where(np.isfinite(small), small, 0.0)
    small = ndimage.gaussian_filter(small, 4.0)
    small_scatter = _mad_std(small[::2, ::2]) or scatter
    hx, hy = head
    dist = np.hypot(sx - hx, sy - hy)
    # head extent: azimuthal median above two block scatters
    head_radius = 200.0
    for radius in range(100, 2000, 50):
        ring = (dist >= radius) & (dist < radius + 50)
        if ring.sum() < 20 or np.median(small[ring]) < 2.0 * small_scatter:
            head_radius = max(200.0, 1.5 * radius)
            break
    found = []
    for radius in (300, 500, 800, 1200, 1600, 2000, 2500):
        angles = np.arange(-180.0, 180.0, 0.5)
        px = (hx + radius * np.cos(np.radians(angles))) / fine - 0.5
        py = (hy + radius * np.sin(np.radians(angles))) / fine - 0.5
        inside = (px >= 0) & (py >= 0) & (px <= small.shape[1] - 1) & (py <= small.shape[0] - 1)
        if inside.sum() < 90:
            continue
        values = ndimage.map_coordinates(small, [py[inside], px[inside]], order=1)
        best = int(np.argmax(values))
        if values[best] > 3.0 * small_scatter:
            found.append((radius, float(angles[inside][best]), float(values[best] / small_scatter)))
    axis = None
    if found:
        angles_found = np.radians([a for _, a, _ in found])
        axis = float(np.degrees(np.arctan2(np.median(np.sin(angles_found)), np.median(np.cos(angles_found)))))
    bdist = np.hypot(bx - hx, by - hy)
    mask = bdist < head_radius
    if axis is not None:
        along = (bx - hx) * math.cos(math.radians(axis)) + (by - hy) * math.sin(math.radians(axis))
        across = -(bx - hx) * math.sin(math.radians(axis)) + (by - hy) * math.cos(math.radians(axis))
        mask |= (along > 0) & (np.abs(across) < 1.5 * np.maximum(150.0, 0.1 * along))
    detected = np.isfinite(residual) & (residual > 3.0 * scatter)
    labels, _ = ndimage.label(detected | mask)
    touching = np.unique(labels[mask & (labels > 0)])
    mask |= np.isin(labels, touching[touching > 0]) & detected
    mask = ndimage.binary_dilation(mask, iterations=1)
    info = dict(
        head_radius_px=head_radius,
        tail_axis_deg=axis,
        tail_azimuth_by_radius=[dict(r=r, deg=a, peak_over_scatter=s) for r, a, s in found],
        block_scatter=float(scatter),
        excluded_blocks=int(mask.sum()),
        total_blocks=int(mask.size),
    )
    return mask, info


def _expand_blocks(mask: NDArray[np.bool_], shape: tuple[int, int]) -> NDArray[np.bool_]:
    full = np.repeat(np.repeat(mask, BLOCK, axis=0), BLOCK, axis=1)
    out = np.zeros(shape, bool)
    h, w = min(shape[0], full.shape[0]), min(shape[1], full.shape[1])
    out[:h, :w] = full[:h, :w]
    if h < shape[0]:
        out[h:, :w] = out[h - 1 : h, :w]
    if w < shape[1]:
        out[:, w:] = out[:, w - 1 : w]
    return out


def _fit_sky(image: Array, exclude: NDArray[np.bool_], region: NDArray[np.bool_]) -> tuple[Array, dict[str, Any]]:
    shape = image.shape
    medians, fraction = _block_medians(image, exclude)
    bx, by = _block_centres(shape, BLOCK)
    usable = np.isfinite(medians) & (fraction < 0.5) & ~region
    if usable.sum() < 12:
        raise _fail("SKY_UNMEASURABLE", "fewer than 12 sky blocks outside the comet")
    design = _sky_design(bx, by, shape)
    coef, keep, scatter = _robust_fit(design[usable], medians[usable])
    z = medians[usable]
    residual = z - design[usable] @ coef
    ys = np.arange(shape[0], dtype=np.float64)
    xs = np.arange(shape[1], dtype=np.float64)
    half_w, half_h = shape[1] / 2.0, shape[0] / 2.0
    scale = max(half_w, half_h)
    u = ((xs - half_w) / scale)[None, :]
    v = ((ys - half_h) / scale)[:, None]
    model = (coef[0] + coef[1] * u + coef[2] * v + coef[3] * (u * u + v * v)).astype(np.float32)
    # the smooth residual surface: masked block medians of the residual, normalised Gaussian (6 blocks)
    block_residual = np.where(usable, medians - design @ coef, 0.0)
    weight = usable.astype(np.float64)
    den = ndimage.gaussian_filter(weight, SURFACE_SIGMA_BLOCKS, mode="nearest")
    num = ndimage.gaussian_filter(block_residual * weight, SURFACE_SIGMA_BLOCKS, mode="nearest")
    surface_blocks = num / np.maximum(den, 1e-6)
    surface = _bilinear_blocks(surface_blocks, shape, BLOCK)
    model += surface
    info = dict(
        coef_c0_c1u_c2v_c3rho2=[float(c) for c in coef],
        blocks_used=int(usable.sum()),
        blocks_kept=int(keep.sum()),
        block_rms_before=float(np.std(z - np.median(z))),
        block_rms_after_plane_rho2=float(np.std(residual[keep])),
        block_rms_after=float(np.std((medians - design @ coef - surface_blocks)[usable][keep])),
        surface_peak_to_valley_adu=float(surface_blocks.max() - surface_blocks.min()),
        surface_max_abs_in_comet_region_adu=float(np.max(np.abs(surface_blocks[region]))) if region.any() else 0.0,
    )
    return model, info


def _bilinear_blocks(values: NDArray[np.float64], shape: tuple[int, int], size: int) -> Array:
    """Bilinear interpolation of block-centre values to every pixel (constant beyond the outer centres)."""

    def weights(n_pixels: int, n_blocks: int) -> NDArray[np.float64]:
        position = np.clip((np.arange(n_pixels) + 0.5) / size - 0.5, 0.0, n_blocks - 1.0)
        low = np.minimum(np.floor(position).astype(int), max(n_blocks - 2, 0))
        frac = position - low
        matrix = np.zeros((n_pixels, n_blocks))
        matrix[np.arange(n_pixels), low] = 1.0 - frac
        if n_blocks > 1:
            matrix[np.arange(n_pixels), low + 1] += frac
        return matrix

    ay = weights(shape[0], values.shape[0])
    ax = weights(shape[1], values.shape[1])
    return (ay @ values @ ax.T).astype(np.float32)


def _pixel_noise(image: Array, blank: NDArray[np.bool_]) -> float:
    """Robust per-pixel sky noise: deviations from the 64-px block medians, correlated noise included."""

    medians, _ = _block_medians(image, ~blank)
    level = _expand_blocks(np.where(np.isfinite(medians), medians, 0.0).astype(np.float32), image.shape)
    usable = blank & _expand_blocks(np.isfinite(medians), image.shape)
    return _mad_std((image - level)[::2, ::2][usable[::2, ::2]])


def _fill_under_footprints(
    image: Array,
    foot: NDArray[np.bool_],
    grown: NDArray[np.bool_],
    source: Array,
    dens: list[tuple[float, Array, NDArray[np.bool_]]],
    feather: Array,
    ring_weight: Array,
    ring_den: Array,
) -> tuple[Array, Array, int]:
    """The smooth of the ``source`` pixels replaces ``foot``; in the ring beyond it only the smooth part changes.

    Returns the change to apply, the smooth itself and the count of pixels no scale could fill.
    """

    best = image.copy()
    filled = np.zeros(image.shape, bool)
    for index, (sigma, den, _) in enumerate(dens):
        if sigma <= 4.0:
            num = ndimage.gaussian_filter(image * source, sigma, truncate=3.0)
        else:
            num = _coarse_gaussian(image * source, sigma)
        enough = FILL_MINIMUM_WEIGHT if index < len(dens) - 1 else 0.02
        ok = (den > enough) & ~filled & grown
        best[ok] = num[ok] / den[ok]
        filled |= ok
    # in the ring the layer keeps its own noise: only its smooth departure from the fill is taken out
    departure = ndimage.gaussian_filter((image - best) * ring_weight, FILL_RING_SIGMA, truncate=3.0)
    departure = np.where(ring_den > 0.05, departure / np.maximum(ring_den, 0.05), 0.0)
    target = np.where(foot, best, image - departure * ring_weight)
    return (feather * (target - image)).astype(np.float32), best, int((grown & ~filled).sum())


def _coarse_gaussian(image: Array, sigma: float, factor: int = 4) -> Array:
    """A wide Gaussian on 4-px block means, repeated back to full size."""

    h, w = image.shape
    ph, pw = -h % factor, -w % factor
    padded = np.pad(image, ((0, ph), (0, pw)), mode="edge")
    small = padded.reshape(padded.shape[0] // factor, factor, padded.shape[1] // factor, factor).mean(axis=(1, 3))
    small = ndimage.gaussian_filter(small, sigma / factor, truncate=3.0)
    return np.repeat(np.repeat(small, factor, axis=0), factor, axis=1)[:h, :w].astype(np.float32)


def _footprint_sources(
    stars: list[Array], foot: NDArray[np.bool_], sigma_psf: float, noise: float
) -> tuple[NDArray[np.int32], int, NDArray[np.int64], NDArray[np.bool_]]:
    """Footprints from the star layer's support; the number of peaks in each; flat (saturated) tops."""

    labels, count = ndimage.label(foot)
    total = np.sum(stars, axis=0)
    smooth = ndimage.gaussian_filter(total, 0.5 * sigma_psf, truncate=3.0)
    size = 2 * max(1, int(round(1.1775 * sigma_psf))) + 1
    peak_of_label = np.zeros(count + 1, np.float32)
    if count:
        peak_of_label[1:] = ndimage.maximum(smooth, labels, np.arange(1, count + 1))
    smooth_noise = noise * len(stars) ** 0.5 / (2.0 * math.sqrt(math.pi) * 0.5 * sigma_psf)
    threshold = np.maximum(5.0 * smooth_noise, 0.02 * peak_of_label[labels])
    peaks = (smooth == ndimage.maximum_filter(smooth, size=size)) & foot & (smooth > threshold)
    peak_labels, n_peaks = ndimage.label(peaks, structure=np.ones((3, 3)))
    owner = np.zeros(n_peaks + 1, np.int64)
    if n_peaks:
        owner[1:] = ndimage.maximum(labels, peak_labels, np.arange(1, n_peaks + 1)).astype(np.int64)
    seeds = np.bincount(owner[1:], minlength=count + 1)
    # flat tops: more pixels within 3 % of the raw peak than a PSF of this width can have
    flat = np.zeros(count + 1, bool)
    expected = math.pi * (0.25 * sigma_psf) ** 2
    for channel in stars:
        if not count:
            break
        peak = np.zeros(count + 1, np.float32)
        peak[1:] = ndimage.maximum(channel, labels, np.arange(1, count + 1))
        near = (channel >= 0.97 * peak[labels]) & foot & (peak[labels] > 0)
        n_near = np.bincount(labels[near], minlength=count + 1)
        flat |= n_near > 3.0 * expected + 6
    return labels.astype(np.int32), count, seeds, flat


def _curve_parameters(v_peak: float, sigma_sky: float) -> tuple[float, float]:
    span = COMET_CEILING - SKY_LEVEL

    def gap(log_beta: float) -> float:
        beta = math.exp(log_beta)
        return span / (beta * math.asinh(v_peak / beta)) * sigma_sky - DISPLAY_NOISE

    low, high = math.log(v_peak) - 40.0, math.log(v_peak) + 20.0
    if gap(low) * gap(high) > 0:
        raise _fail("CURVE_UNSOLVABLE", "no asinh softening gives the display sky noise")
    beta = math.exp(brentq(gap, low, high, xtol=1e-12))
    return span / math.asinh(v_peak / beta), beta


def _weighted(layers: list[Array], weights: NDArray[np.float64]) -> Array:
    total = np.zeros(layers[0].shape, np.float32)
    for layer, w in zip(layers, weights):
        total += np.float32(w) * layer
    return total


def _snr_smooth(layer: Array, weight: Array, sigma_lo: float, sigma_hi: float) -> Array:
    """Gaussian sigma_lo at low S/N, sigma_hi at high S/N, blended by the weight map."""

    lo = ndimage.gaussian_filter(layer, sigma_lo, truncate=3.0)
    return (lo + weight * (ndimage.gaussian_filter(layer, sigma_hi, truncate=3.0) - lo)).astype(np.float32)


def _tail_structure_gain(luminance: Array, head_xy: tuple[float, float], pixel_noise: float) -> Array:
    """Local contrast of the tail's streamers, as a factor for every channel of the star-free comet layer.

    The comet's structure between the two scales, relative to its smooth level, is multiplied by
    ``1 + TAIL_STRUCTURE_GAIN``. Nothing changes near the head, whose steep profile would get a dark ring, or
    where the smooth level does not stand clear of the noise, so the sky next to the tail keeps its level.
    """

    fine_scale, broad_scale = TAIL_STRUCTURE_SCALES
    fine = _coarse_gaussian(luminance, fine_scale)
    broad = _coarse_gaussian(luminance, broad_scale)
    noise = np.float32(pixel_noise / math.sqrt(4.0 * math.pi * fine_scale * fine_scale))
    t = np.clip((broad / noise - TAIL_STRUCTURE_SNR[0]) / (TAIL_STRUCTURE_SNR[1] - TAIL_STRUCTURE_SNR[0]), 0.0, 1.0)
    weight = t * t * (3.0 - 2.0 * t)
    yy, xx = np.ogrid[: luminance.shape[0], : luminance.shape[1]]
    near, far = TAIL_STRUCTURE_FROM_HEAD
    t = np.clip((np.hypot(xx - head_xy[0], yy - head_xy[1]) - near) / (far - near), 0.0, 1.0).astype(np.float32)
    weight = weight * (t * t * (3.0 - 2.0 * t))
    gain = 1.0 + TAIL_STRUCTURE_GAIN * weight * (fine - broad) / np.maximum(broad, noise)
    return np.clip(gain, 1.0 / TAIL_STRUCTURE_LIMIT, TAIL_STRUCTURE_LIMIT).astype(np.float32)


def _apply_curve(linear: list[Array], amplitude: float, beta: float) -> list[Array]:
    brightest = np.maximum.reduce(linear) if len(linear) > 1 else linear[0]
    positive = np.maximum(brightest, 0.0)
    with np.errstate(all="ignore"):
        gain = np.where(
            positive > 1e-6 * beta,
            np.minimum(amplitude * np.arcsinh(positive / beta), 1.0 - SKY_LEVEL) / positive,
            amplitude / beta,
        ).astype(np.float32)
    return [(SKY_LEVEL + gain * channel).astype(np.float32) for channel in linear]


def _publish(temporary: Path, destination: Path) -> None:
    try:
        atomic_publish_file(temporary, destination, what="comet picture")
    except CalibrationError as error:
        raise _fail("OUTPUT_EXISTS", f"refusing to overwrite {destination.name}") from error


def render_comet_picture(
    comet: Mapping[str, Path],
    stars: Mapping[str, Path],
    destination_png: Path,
    destination_16bit: Path | None,
    *,
    head_xy: tuple[float, float],
    stellar_fwhm_pixels: float,
    flip_vertical: bool,
) -> dict:
    """Render the comet and star layers into a new 8-bit (and 16-bit) sRGB PNG; return the record."""

    started = time.perf_counter()
    destination_png = Path(destination_png)
    targets = [destination_png] + ([Path(destination_16bit)] if destination_16bit is not None else [])
    for target in targets:
        if target.suffix.casefold() != ".png":
            raise _fail("FORMAT_UNSUPPORTED", f"{target.name} must end in .png")
        if target.exists() or os.path.lexists(target):
            raise _fail("OUTPUT_EXISTS", f"refusing to overwrite {target.name}")
    if not comet or set(comet) != set(stars):
        raise _fail("FILTERS_MISMATCH", "comet and star layers must name the same filters")
    if not (math.isfinite(stellar_fwhm_pixels) and stellar_fwhm_pixels > 0):
        raise _fail("FWHM_INVALID", "stellar FWHM must be a positive number of pixels")
    colour = set(comet) == set(COLOUR_FILTERS)
    names = list(COLOUR_FILTERS) if colour else sorted(comet)
    comet_layers = [_read_layer(Path(comet[name])) for name in names]
    star_layers = [_read_layer(Path(stars[name])) for name in names]
    shape = comet_layers[0].shape
    if any(layer.shape != shape for layer in comet_layers + star_layers):
        raise _fail("SHAPE_MISMATCH", "all layers must share one grid")
    if min(shape) < 2 * BLOCK:
        raise _fail("TOO_SMALL", "layers must be at least 128 px on each side")
    hx, hy = float(head_xy[0]), float(head_xy[1])
    if not (0 <= hx < shape[1] and 0 <= hy < shape[0]):
        raise _fail("HEAD_OUTSIDE", "the nucleus lies outside the layers")
    sigma_psf = stellar_fwhm_pixels / 2.3548
    valid = np.logical_and.reduce([np.isfinite(layer) for layer in comet_layers + star_layers])
    for layer in comet_layers + star_layers:
        np.copyto(layer, 0.0, where=~valid)
    foot = np.logical_or.reduce([layer != 0 for layer in star_layers]) & valid
    record: dict[str, Any] = dict(
        filters=names,
        mode="colour" if colour else "grayscale",
        shape=[int(shape[0]), int(shape[1])],
        head_xy=[hx, hy],
        stellar_fwhm_px=float(stellar_fwhm_pixels),
        sigma_psf_px=float(sigma_psf),
        invalid_pixels=int((~valid).sum()),
        footprint_pixel_fraction=float(foot.mean()),
    )

    # 1. sky per filter, outside the comet found in the data
    exclude = foot | ~valid
    luminance_raw = np.mean(comet_layers, axis=0, dtype=np.float32) if len(names) > 1 else comet_layers[0]
    region_blocks, region_info = _comet_region(luminance_raw, exclude, (hx, hy))
    del luminance_raw
    region = _expand_blocks(region_blocks, shape)
    record["comet_region"] = region_info
    sky: dict[str, Any] = {}
    for name, layer in zip(names, comet_layers):
        model, info = _fit_sky(layer, exclude, region_blocks)
        layer -= model
        np.copyto(layer, 0.0, where=~valid)
        sky[name] = info
    record["sky"] = sky
    blank = valid & ~region & ~ndimage.binary_dilation(foot, iterations=3)
    if blank.mean() < 0.02:
        raise _fail("SKY_UNMEASURABLE", "too little blank sky outside the comet and the stars")
    noise = {name: _pixel_noise(layer, blank) for name, layer in zip(names, comet_layers)}

    # 2. white balance from the star layer: the median bright single field star is neutral
    labels, count, seeds, flat = _footprint_sources(star_layers, foot, sigma_psf, float(np.mean(list(noise.values()))))
    index = np.arange(1, count + 1)
    fluxes = np.stack([ndimage.sum(layer, labels, index) for layer in star_layers], axis=1) if count else np.zeros((0, len(names)))
    npix = np.bincount(labels.ravel(), minlength=count + 1)[1:].astype(np.float64)
    border = np.zeros(count + 1, bool)
    edge_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border[edge_labels] = True
    border[0] = False
    single = (seeds[1:] == 1) & ~border[1:]
    k = {name: 1.0 for name in names}
    if colour:
        g = names.index("G")
        candidates = np.where(single & ~flat[1:] & np.all(fluxes > 0, axis=1))[0]
        candidates = candidates[np.argsort(-fluxes[candidates, g])][:WHITE_BALANCE_SOURCES]
        if candidates.size < 20:
            raise _fail("WHITE_BALANCE_STARS", f"only {candidates.size} unsaturated single stars")
        for j, name in enumerate(names):
            k[name] = float(np.median(fluxes[candidates, g] / fluxes[candidates, j]))
        record["white_balance"] = dict(
            k=k,
            n_sources=int(candidates.size),
            n_flat_topped=int(flat[1:].sum()),
            faintest_G_flux=float(fluxes[candidates[-1], g]),
            rule="k_c = median over the brightest unsaturated single sources of F_G / F_c",
        )
        for j, name in enumerate(names):
            comet_layers[j] *= np.float32(k[name])
            star_layers[j] *= np.float32(k[name])
            noise[name] *= k[name]
        fluxes = fluxes * np.array([k[n] for n in names])[None, :]
    record["pixel_noise"] = noise

    # 3. one colour per footprint: k_c = core sums of star_c / core sum of the star luminance
    composite_noise = np.array([_pixel_noise(layer, blank) for layer in comet_layers])
    lum_weights = (1.0 / composite_noise**2) / np.sum(1.0 / composite_noise**2)
    stellar_range = None
    if colour and count:
        sigma_sum = np.array([noise[n] for n in names])[None, :] * np.sqrt(npix)[:, None]
        good = single & np.all(fluxes / sigma_sum > 20, axis=1) & ~flat[1:]
        if good.sum() < 20:
            raise _fail("STAR_COLOUR_STARS", f"only {int(good.sum())} single stars above S/N 20")
        star_lum = _weighted(star_layers, lum_weights)
        index = np.arange(1, count + 1)
        peak = np.zeros(count + 1, np.float32)
        peak[1:] = ndimage.maximum(star_lum, labels, index)
        core = foot & (star_lum >= 0.3 * peak[labels]) & (peak[labels] > 0)
        core_labels = np.where(core, labels, 0)
        n_core = np.bincount(core_labels.ravel(), minlength=count + 1)[1:]
        core_lum = ndimage.sum(star_lum, core_labels, index)
        core_sums = np.stack([ndimage.sum(layer, core_labels, index) for layer in star_layers], axis=1)
        measurable = (n_core >= 5) & np.all(core_sums > 0, axis=1) & (core_lum > 0)
        # colour per footprint in log(R/G), log(B/G): clamped to the 1-99 % range of the footprints whose core
        # sums have S/N >= 20 in every channel, then shrunk towards their median by snr^2 / (snr^2 + 10^2)
        core_noise = np.array([noise[n] for n in names])[None, :] * np.sqrt(np.maximum(n_core, 1))[:, None]
        core_snr = np.where(measurable, np.min(core_sums / core_noise, axis=1), 0.0)
        safe = np.where(measurable[:, None], core_sums, 1.0)
        log_rg = np.log10(safe[:, 0] / safe[:, 1])
        log_bg = np.log10(safe[:, 2] / safe[:, 1])
        reference = measurable & (core_snr >= 20)
        if reference.sum() < 20:
            reference = measurable
        rg_lo, rg_hi = np.percentile(log_rg[reference], [1, 99])
        bg_lo, bg_hi = np.percentile(log_bg[reference], [1, 99])
        rg_med, bg_med = np.median(log_rg[reference]), np.median(log_bg[reference])
        shrink = core_snr**2 / (core_snr**2 + 100.0)
        log_rg = rg_med + shrink * (np.clip(log_rg, rg_lo, rg_hi) - rg_med)
        log_bg = bg_med + shrink * (np.clip(log_bg, bg_lo, bg_hi) - bg_med)
        r_, b_ = 10.0**log_rg, 10.0**log_bg
        k_g = 1.0 / (lum_weights[0] * r_ + lum_weights[1] + lum_weights[2] * b_)
        k_star = np.stack([r_ * k_g, k_g, b_ * k_g], axis=1)
        table = np.concatenate([np.zeros((1, 3)), k_star], axis=0).astype(np.float32)
        for j in range(3):
            star_layers[j] = (table[labels, j] * star_lum).astype(np.float32)
        del star_lum, core, core_labels
        record["star_colour"] = dict(
            rule="one colour per footprint from its core (star luminance >= 30 % of the peak), clamped to the 1-99 % range of the S/N >= 20 footprints and shrunk to their median by snr^2/(snr^2+100)",
            n_footprints=int(count),
            n_reference=int(reference.sum()),
            n_unmeasurable=int((~measurable).sum()),
            log_rg_range=[float(rg_lo), float(rg_hi)],
            log_bg_range=[float(bg_lo), float(bg_hi)],
            median_log_rg_bg=[float(rg_med), float(bg_med)],
            median_shrink=float(np.median(shrink[measurable])) if measurable.any() else None,
        )
        stellar_range = (rg_lo, rg_hi, bg_lo, bg_hi)

    # 4. comet layer under footprints: its local smooth, so the sky noise is not counted twice
    # round a bright star the comet layer's sky is a few tenths of an ADU off beyond the footprint, which the
    # curve's slope at the sky would draw as a rim: out to one more equivalent radius the smooth part of the layer
    # is replaced as well (its noise stays), and the smooth is taken from beyond a guard band of half that again
    distance, (near_y, near_x) = ndimage.distance_transform_edt(~foot, return_indices=True)
    area = np.bincount(labels.ravel(), minlength=count + 1).astype(np.float64)
    radius_eq = np.sqrt(area / math.pi)
    grow = np.where(radius_eq >= FILL_RING_FROM_RADIUS, radius_eq, 0.0)[labels[near_y, near_x]].astype(np.float32)
    del near_y, near_x
    grown = distance <= grow
    ring = grown & ~foot
    outside = (distance > FILL_GUARD * grow).astype(np.float32)
    del distance, grow
    record["ring_pixel_fraction"] = float(ring.mean())
    feather = np.clip(ndimage.distance_transform_edt(grown) / 4.0, 0.0, 1.0).astype(np.float32)
    ring_weight = ring.astype(np.float32)
    ring_den = ndimage.gaussian_filter(ring_weight, FILL_RING_SIGMA, truncate=3.0)
    dens = []
    for sigma in FILL_SIGMAS:
        den = ndimage.gaussian_filter(outside, sigma, truncate=3.0) if sigma <= 4.0 else _coarse_gaussian(outside, sigma)
        dens.append((sigma, den, den > 0.05))
    unfilled = {}
    changes, smooths = [], []
    for j, name in enumerate(names):
        change, smooth, unfilled[name] = _fill_under_footprints(
            comet_layers[j], foot, grown, outside, dens, feather, ring_weight, ring_den
        )
        changes.append(change)
        smooths.append(smooth)
    # nothing is replaced where the comet stands clear of the smoothed sky noise: there the layer's own values
    # are better than any smooth of a steep coma, which would show as a disc round the star; one strength for
    # every channel, so the replacement cannot tint
    pixel_noise = float(math.sqrt(np.sum((lum_weights * composite_noise) ** 2)))
    level = _weighted(smooths, lum_weights) / np.float32(pixel_noise)
    del smooths
    faint = np.clip(1.0 - (level - FILL_COMET_SNR[0]) / (FILL_COMET_SNR[1] - FILL_COMET_SNR[0]), 0.0, 1.0)
    del level
    for j in range(len(names)):
        comet_layers[j] = (comet_layers[j] + faint * changes[j]).astype(np.float32)
    del changes, faint
    del dens, outside, feather, grown, ring, ring_weight, ring_den
    record["comet_under_footprints"] = dict(unfilled_pixels=unfilled)

    # 5. one S/N weight map from the composite luminance; luminance smoothing for the comet luminance and the
    # stars, the heavier chroma smoothing only for the comet layer's colour differences
    sigma_hi = SIGMA_HI_FACTOR * sigma_psf
    sigma_lo = SIGMA_LO_FACTOR * sigma_psf
    sigma_chroma = SIGMA_CHROMA_FACTOR * sigma_psf
    lum_noise = float(math.sqrt(np.sum((lum_weights * composite_noise) ** 2)))
    lum_lo = ndimage.gaussian_filter(_weighted(comet_layers, lum_weights), sigma_lo, truncate=3.0)
    t = np.clip((lum_lo / np.float32(lum_noise) - SNR_LO) / (SNR_HI - SNR_LO), 0.0, 1.0)
    del lum_lo
    weight = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    del t

    comet_s = [_snr_smooth(layer, weight, sigma_lo, sigma_hi) for layer in comet_layers]
    # a star is the larger of its sharp and its smooth image: the sharp core, the smooth wings, never a dip
    # between them (blending the two by a local weight draws a dark ring where the weight falls); the sharp
    # image counts only where the smooth one stands clear of its own noise
    stars_lo = [ndimage.gaussian_filter(layer, sigma_lo, truncate=3.0) for layer in star_layers]
    smooth_noise = lum_noise / math.sqrt(4.0 * math.pi * sigma_lo * sigma_lo)
    t = np.clip((_weighted(stars_lo, lum_weights) / np.float32(smooth_noise) - STAR_SHARP_SNR[0]) / (STAR_SHARP_SNR[1] - STAR_SHARP_SNR[0]), 0.0, 1.0)
    sharp = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    del t
    stars_s = [
        np.maximum(ndimage.gaussian_filter(layer, sigma_hi, truncate=3.0) * sharp, low).astype(np.float32)
        for layer, low in zip(star_layers, stars_lo)
    ]
    del stars_lo, sharp
    structure = _tail_structure_gain(_weighted(comet_layers, lum_weights), (hx, hy), lum_noise)
    if len(names) > 1:
        comet_lum = _weighted(comet_s, lum_weights)
        chroma = [ndimage.gaussian_filter(layer, sigma_chroma, truncate=3.0) for layer in comet_layers]
        chroma_lum = _weighted(chroma, lum_weights)
        # colour differences of pure noise carry no colour: they fade out where the comet does not stand
        # clear of the noise at the colour smoothing's scale, so the sky's noise is neutral
        chroma_noise = np.float32(lum_noise / math.sqrt(4.0 * math.pi * sigma_chroma * sigma_chroma))
        t = np.clip((chroma_lum / chroma_noise - CHROMA_SNR[0]) / (CHROMA_SNR[1] - CHROMA_SNR[0]), 0.0, 1.0)
        coloured = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        del t
        linear = []
        for j in range(len(names)):
            d_chroma = (chroma[j] - chroma_lum) * coloured
            d_lum = comet_s[j] - comet_lum
            linear.append(((comet_lum + d_chroma + weight * (d_lum - d_chroma)) * structure + stars_s[j]).astype(np.float32))
        del chroma, chroma_lum, comet_lum, d_chroma, d_lum, coloured
    else:
        linear = [comet_s[0] * structure + stars_s[0]]
    record["tail_structure"] = dict(
        gain=TAIL_STRUCTURE_GAIN,
        scales_px=list(TAIL_STRUCTURE_SCALES),
        from_head_px=list(TAIL_STRUCTURE_FROM_HEAD),
        factor_range=[float(structure.min()), float(structure.max())],
        changed_pixel_fraction=float(np.mean(np.abs(structure - 1.0) > 0.01)),
    )
    del structure
    del comet_s, stars_s, comet_layers
    record["smoothing"] = dict(
        sigma_hi_px=float(sigma_hi),
        sigma_lo_px=float(sigma_lo),
        sigma_chroma_px=float(sigma_chroma) if len(names) > 1 else None,
        snr_hi=SNR_HI,
        snr_lo=SNR_LO,
        luminance_pixel_noise=float(lum_noise),
        composite_channel_noise=composite_noise.tolist(),
        luminance_weights=lum_weights.tolist(),
        weight_hi_fraction=float(np.mean(weight > 0.5)),
    )
    del weight

    # 6. curve
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    radius = np.hypot(xx - hx, yy - hy).astype(np.float32)
    nucleus = radius <= max(3.0, 1.5 * stellar_fwhm_pixels)
    if np.any(nucleus & ~foot):
        nucleus &= ~foot
    brightest = np.maximum.reduce(linear) if len(names) > 1 else linear[0]
    v_peak = float(brightest[nucleus].max())
    del brightest
    composite_lum = _weighted(linear, lum_weights)
    sigma_sky = _pixel_noise(composite_lum, blank)
    if not (v_peak > 0 and math.isfinite(sigma_sky) and sigma_sky > 0):
        raise _fail("CURVE_UNSOLVABLE", "the nucleus peak or the sky noise is not positive")
    amplitude, beta = _curve_parameters(v_peak, sigma_sky)
    display = _apply_curve(linear, amplitude, beta)
    # the curve is not linear, so noise moves each channel's sky median by a few thousandths: one constant per
    # channel puts the sky back on the same level
    sky_offsets = [float(SKY_LEVEL - np.median(d[::4, ::4][blank[::4, ::4]])) for d in display]
    display = [d + offset for d, offset in zip(display, sky_offsets)]
    out_of_range = np.logical_or.reduce([d < 0 for d in display])
    capped = np.maximum.reduce(display) >= 1.0 - 1e-6
    record["curve"] = dict(
        b=SKY_LEVEL,
        sky_offsets=sky_offsets,
        ceiling=COMET_CEILING,
        v_peak=v_peak,
        sigma_sky_luminance=sigma_sky,
        beta=beta,
        A=amplitude,
        display_noise_target=DISPLAY_NOISE,
        below_zero_pixel_fraction=float(out_of_range.mean()),
        pixels_at_cap=int(capped.sum()),
        star_footprint_pixels_at_cap=int((capped & ndimage.binary_dilation(foot, iterations=2)).sum()),
    )
    del out_of_range, capped
    # the curve caps the brightest channel at 1; only values below 0 are clipped
    display = [np.clip(d, 0.0, 1.0) for d in display]
    record["checks"] = _checks(display, linear, radius, foot, blank, valid, region_info["tail_axis_deg"], stellar_fwhm_pixels, labels, single, stellar_range, star_layers, fluxes, lum_weights, [SKY_LEVEL + offset for offset in sky_offsets])
    del linear, star_layers

    # 7. outputs
    pixels = np.stack(display, axis=-1) if colour else display[0]
    del display
    if flip_vertical:
        pixels = pixels[::-1]
    pixels8 = np.rint(pixels * 255.0).astype(np.uint8)
    temporaries: list[Path] = []
    try:
        temporary = temporary_output(destination_png)
        temporaries.append(temporary)
        Image.fromarray(np.ascontiguousarray(pixels8)).save(temporary, format="PNG", optimize=False, compress_level=1)
        del pixels8
        temporary16 = None
        if destination_16bit is not None:
            temporary16 = temporary_output(Path(destination_16bit))
            temporaries.append(temporary16)
            pixels16 = np.rint(pixels * 65535.0).astype(np.uint16)
            if colour:
                _write_png16(temporary16, np.ascontiguousarray(pixels16))
            else:
                Image.fromarray(np.ascontiguousarray(pixels16)).save(temporary16, format="PNG", optimize=False, compress_level=1)
            del pixels16
        _publish(temporary, destination_png)
        if temporary16 is not None:
            _publish(temporary16, Path(destination_16bit))
    finally:
        for path in temporaries:
            remove_file(path)
    record["outputs"] = dict(
        png8=destination_png.name,
        png16=Path(destination_16bit).name if destination_16bit is not None else None,
        flipped_vertically=bool(flip_vertical),
    )
    record["seconds"] = round(time.perf_counter() - started, 2)
    return record


def _box_mean(image: Array, mask: NDArray[np.bool_], cx: float, cy: float, half: int = 50) -> float | None:
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    if x0 < 0 or y0 < 0 or x0 + 2 * half > image.shape[1] or y0 + 2 * half > image.shape[0]:
        return None
    sub = image[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    keep = ~mask[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    if keep.sum() < 500:
        return None
    return float(sub[keep].mean())


def _checks(
    display: list[Array],
    linear: list[Array],
    radius: Array,
    foot: NDArray[np.bool_],
    blank: NDArray[np.bool_],
    valid: NDArray[np.bool_],
    tail_axis: float | None,
    fwhm: float,
    labels: NDArray[np.int32],
    single: NDArray[np.bool_],
    stellar_range: tuple[Any, ...] | None,
    star_layers: list[Array],
    fluxes: NDArray[np.float64],
    lum_weights: NDArray[np.float64],
    zero_levels: list[float],
) -> dict[str, Any]:
    shape = display[0].shape
    checks: dict[str, Any] = {}
    stars_wide = ndimage.binary_dilation(foot, iterations=3)
    # sky level, whole picture and 8 x 12 blocks
    medians = [float(np.median(d[::2, ::2][blank[::2, ::2]])) for d in display]
    ys = np.linspace(0, shape[0], 9).astype(int)
    xs = np.linspace(0, shape[1], 13).astype(int)
    table = np.full((len(display), 8, 12), np.nan)
    for i in range(8):
        for j in range(12):
            keep = blank[ys[i] : ys[i + 1], xs[j] : xs[j + 1]]
            if keep.mean() > 0.3:
                for c, d in enumerate(display):
                    table[c, i, j] = np.median(d[ys[i] : ys[i + 1], xs[j] : xs[j + 1]][keep])
    dev = float(np.nanmax(np.abs(table - SKY_LEVEL))) if np.isfinite(table).any() else float("nan")
    lum = _weighted(display, lum_weights)
    display_noise = _pixel_noise(lum, blank)
    # fine-scale display noise in the wings of faint single stars against the sky around them
    count = int(labels.max())
    if count and single.any():
        high_pass = lum - ndimage.uniform_filter(lum, 15)
        total = fluxes.sum(axis=1)
        faint = single & (total > 0) & (total <= np.median(total[single & (total > 0)]))
        star_light = np.sum(star_layers, axis=0)
        peaks = np.array(ndimage.maximum_position(star_light, labels, np.arange(1, count + 1)), np.float64).reshape(-1, 2)
        del star_light
        fy, fx = np.nonzero(foot)
        lab = labels[fy, fx] - 1
        wing = faint[lab] & (np.hypot(fy - peaks[lab, 0], fx - peaks[lab, 1]) > fwhm) & (radius[fy, fx] > 700)
        near = ndimage.binary_dilation(foot, iterations=int(3 * fwhm)) & blank
        inside = _mad_std(high_pass[fy[wing], fx[wing]])
        around = _mad_std(high_pass[near])
        footprint_noise = dict(n_wing_pixels=int(wing.sum()), n_faint_sources=int(faint.sum()), inside=inside, around=around,
                               ratio=inside / around if around > 0 else None, pass_=bool(around > 0 and inside <= 1.3 * around))
        del high_pass
    else:
        footprint_noise = None
    checks["faint_star_noise"] = footprint_noise
    # the five brightest stars keep one colour from the core to 2 FWHM
    if len(display) == 3 and count:
        order = np.argsort(-fluxes.sum(axis=1))
        star_light = np.sum(star_layers, axis=0)
        bright = []
        for i in order:
            if len(bright) == 5:
                break
            py, px = ndimage.maximum_position(star_light, labels, i + 1)
            r2 = 1.0 * fwhm
            if not (r2 + 2 <= py < shape[0] - r2 - 2 and r2 + 2 <= px < shape[1] - r2 - 2):
                continue
            core = np.array([d[py, px] - SKY_LEVEL for d in display], np.float64)
            y0, x0 = int(py - r2 - 2), int(px - r2 - 2)
            sub_r = np.hypot(*np.ogrid[y0 - py : py + r2 + 3 - py, x0 - px : px + r2 + 3 - px])
            ring = np.abs(sub_r - r2) < 1.0
            wing = np.array([d[y0 : y0 + sub_r.shape[0], x0 : x0 + sub_r.shape[1]][ring].mean() - SKY_LEVEL for d in display])
            ratios = lambda v: [v[0] / v[1], v[2] / v[1]]
            rc, rw = ratios(core), ratios(wing)
            change = max(abs(a / b - 1.0) for a, b in zip(rw, rc))
            bright.append(dict(xy=[int(px), int(py)], core_display=(core + SKY_LEVEL).tolist(), core_RG_BG=rc, wing_1fwhm_RG_BG=rw, max_change=float(change)))
        del star_light
        checks["bright_star_colour"] = dict(stars=bright, pass_=bool(all(b["max_change"] <= 0.05 for b in bright)))
    checks["sky"] = dict(
        median_per_channel=medians,
        pass_median=bool(all(abs(m - SKY_LEVEL) <= 0.004 for m in medians)),
        block_table=np.round(table, 4).tolist(),
        block_max_abs_dev=dev,
        blocks_used=int(np.isfinite(table[0]).sum()),
        pass_blocks=bool(dev <= 0.008),
        display_noise=display_noise,
        display_noise_per_channel=[_pixel_noise(d, blank) for d in display],
        clipped_at_zero_per_channel=[float(np.mean(d[::3, ::3][blank[::3, ::3]] <= 0.0)) for d in display],
    )
    ratios = [n / display_noise for n in checks["sky"]["display_noise_per_channel"]]
    checks["sky"]["channel_over_luminance_noise"] = ratios
    checks["sky"]["pass_chroma_noise"] = bool(max(ratios) <= 1.25)
    # head: per-channel azimuthal-mean profile, no plateau, no blown pixel
    rmax = 150
    rint = np.minimum(radius, rmax + 1).astype(np.int32)
    head_ok = (radius <= rmax) & ~stars_wide & valid
    counts = np.bincount(rint[head_ok], minlength=rmax + 2)[: rmax + 1]
    profiles = [np.bincount(rint[head_ok], weights=d[head_ok], minlength=rmax + 2)[: rmax + 1] / np.maximum(counts, 1) for d in display]
    sq = [np.bincount(rint[head_ok], weights=d[head_ok].astype(np.float64) ** 2, minlength=rmax + 2)[: rmax + 1] / np.maximum(counts, 1) for d in display]
    rises = []
    monotonic = True
    for prof, s2 in zip(profiles, sq):
        err = np.sqrt(np.maximum(s2 - prof**2, 0) / np.maximum(counts, 1))
        rise = np.diff(prof) - 3.0 * np.sqrt(err[1:] ** 2 + err[:-1] ** 2)
        # beyond where the profile reaches the sky noise the azimuthal mean is noise
        reach = int(np.argmax(prof < SKY_LEVEL + 3 * display_noise)) or rmax
        rises.append(float(np.max(np.diff(prof)[: max(reach, 2)])))
        monotonic &= bool(np.all(rise[: max(reach, 2)] <= 0))
    brightest = np.max(profiles, axis=0)
    slope = np.abs(np.diff(brightest[:60]))
    run = longest = 0
    for flat_step in slope < 0.0005:
        run = run + 1 if flat_step else 0
        longest = max(longest, run)
    head_pixels = (radius < 60) & ~stars_wide
    head_max = float(max(d[head_pixels].max() for d in display))
    peak = float(max(d[radius <= max(3.0, 1.5 * fwhm)].max() for d in display))
    checks["head"] = dict(
        profile_brightest=[round(float(v), 4) for v in brightest[:61]],
        profiles_monotonic=monotonic,
        max_step_up_per_channel=rises,
        longest_flat_run_px_r_lt_60=int(longest),
        pass_no_plateau=bool(longest <= 6),
        peak=peak,
        pass_peak=bool(peak <= 0.96),
        head_max_pixel=head_max,
        pass_no_blown_pixel=bool(head_max < 0.99),
    )
    # tail contrast against the sides
    tail: dict[str, Any] = {}
    if tail_axis is not None:
        hy, hx = np.unravel_index(int(np.argmin(radius)), radius.shape)
        for r in TAIL_RADII:
            vals = {}
            for offset in (-20.0, 0.0, 20.0):
                a = math.radians(tail_axis + offset)
                vals[offset] = _box_mean(lum, stars_wide, hx + r * math.cos(a), hy + r * math.sin(a))
            if None in vals.values():
                tail[str(r)] = None
            else:
                contrast = vals[0.0] - 0.5 * (vals[-20.0] + vals[20.0])
                tail[str(r)] = dict(on_axis=vals[0.0], contrast=contrast, contrast_over_display_noise=contrast / display_noise)
    checks["tail_contrast"] = tail
    # colour kept at a bright unsaturated coma pixel
    if len(display) == 3:
        # the coma pixel whose faintest channel is brightest, every channel below the ceiling
        faintest = np.minimum.reduce(display)
        bright = (radius >= 8) & (radius < 40) & ~stars_wide & (np.maximum.reduce(display) < COMET_CEILING)
        if bright.any():
            ys_, xs_ = np.nonzero(bright)
            pick = int(np.argmax(faintest[ys_, xs_]))
            y, x = ys_[pick], xs_[pick]
            # zero light sits at the sky level plus the channel's constant, not at the sky's median
            out = np.array([d[y, x] - zero for d, zero in zip(display, zero_levels)], np.float64)
            lin = np.array([layer[y, x] for layer in linear], np.float64)
            g = 1
            error = float(np.max(np.abs((out / out[g]) / (lin / lin[g]) - 1.0)))
            checks["colour_kept"] = dict(pixel_xy=[int(x), int(y)], display=out.tolist(), linear=lin.tolist(), max_ratio_error=error, pass_=bool(error <= 0.01))
        else:
            checks["colour_kept"] = None
    # every single-seed source inside the stellar colour range (footprint sums of the final linear star light)
    if stellar_range is not None:
        rg_lo, rg_hi, bg_lo, bg_hi = stellar_range
        count = int(labels.max())
        index = np.arange(1, count + 1)
        sums = np.stack([ndimage.sum(layer, labels, index) for layer in star_layers], axis=1)
        ok = single & np.all(sums > 0, axis=1)
        lrg = np.log10(sums[ok, 0] / sums[ok, 1])
        lbg = np.log10(sums[ok, 2] / sums[ok, 1])
        # 0.01 dex allows for the light the final Gaussian moves between touching footprints
        outside = (lrg < rg_lo - 0.01) | (lrg > rg_hi + 0.01) | (lbg < bg_lo - 0.01) | (lbg > bg_hi + 0.01)
        checks["star_colour_range"] = dict(n_single_checked=int(ok.sum()), n_outside=int(outside.sum()), pass_=bool(outside.sum() == 0),
                                           outside=[dict(label=int(i + 1), flux=sums[i].tolist()) for i in np.nonzero(ok)[0][outside][:10]])
    return checks


__all__ = ["render_comet_picture"]
