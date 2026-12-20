"""Find a moving comet in star-registered frames without user marks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

from ..image_io.fits import CalibrationError

NOT_FOUND = (
    "The comet could not be found automatically. Mark the comet's central condensation "
    "in two well-spaced frames of this session and run again."
)
LONG_EDGE = 1600  # binned working resolution
SIGMA = 8.0
MIN_SEPARATION = 10.0  # native pixels


def _binned(path: Path, factor: int) -> np.ndarray:
    with fits.open(path, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
    if data.ndim != 2:
        raise CalibrationError("COMET_GEOMETRY_INVALID", "Registered frame is not 2-D", path=str(path))
    h, w = (data.shape[0] // factor) * factor, (data.shape[1] // factor) * factor
    data = data[:h, :w]
    data = np.where(np.isfinite(data) & (data != 0), data, np.nan)
    blocks = data.reshape(h // factor, factor, w // factor, factor)
    with np.errstate(all="ignore"):
        return np.nanmean(blocks, axis=(1, 3)).astype(np.float32)


def _without_sky(image: np.ndarray) -> np.ndarray:
    """Subtract a clipped quadratic fitted to 8x8 block medians."""
    b = 8
    h, w = (image.shape[0] // b) * b, (image.shape[1] // b) * b
    with np.errstate(all="ignore"):
        med = np.nanmedian(image[:h, :w].reshape(h // b, b, w // b, b), axis=(1, 3))
    gy, gx = np.indices(med.shape)
    x, y, z = (gx.ravel() + 0.5) * b / w, (gy.ravel() + 0.5) * b / h, med.ravel()
    use = np.isfinite(z)
    if use.sum() < 12:
        raise CalibrationError("COMET_NOT_FOUND", NOT_FOUND)

    def design(u, v):
        return np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])

    a = design(x, y)
    for _ in range(5):
        coef, *_ = np.linalg.lstsq(a[use], z[use], rcond=None)
        r = z - a @ coef
        s = 1.4826 * np.median(np.abs(r[use])) + 1e-12
        nxt = np.isfinite(z) & (np.abs(r) < 3 * s)
        if nxt.sum() < 12 or np.array_equal(nxt, use):
            break
        use = nxt
    yy, xx = np.indices(image.shape)
    sky = design((xx.ravel() + 0.5) / w, (yy.ravel() + 0.5) / h) @ coef
    return image - sky.reshape(image.shape).astype(np.float32)


def _stack(frames: list[np.ndarray]) -> np.ndarray:
    """Mean without each pixel's extreme pair: drops satellites and hits, keeps a moving core."""
    cube = np.stack(frames)
    with np.errstate(all="ignore"):
        if len(frames) < 5:
            return np.nanmean(cube, axis=0)
        n = np.isfinite(cube).sum(axis=0)
        total = np.nansum(cube, axis=0) - np.nanmax(cube, axis=0) - np.nanmin(cube, axis=0)
        return np.where(n >= 3, total / np.maximum(n - 2, 1), np.nan)


def _blobs(ds: np.ndarray, mask: np.ndarray, scale: int) -> list[tuple[float, np.ndarray]]:
    labels, count = ndimage.label(mask)
    out = []
    for k in range(1, count + 1):
        yy, xx = np.nonzero(labels == k)
        v = ds[yy, xx]
        j = int(np.argmax(np.abs(v)))
        # Centroid of the upper half of the blob, in native pixels.
        top = np.abs(v) >= 0.5 * abs(v[j])
        w = np.abs(v[top])
        cx, cy = (xx[top] * w).sum() / w.sum(), (yy[top] * w).sum() / w.sum()
        out.append((float(v[j]), np.array([cx * scale + (scale - 1) / 2, cy * scale + (scale - 1) / 2])))
    return out


def find_pair(paths: Sequence[Path], times: np.ndarray) -> tuple[int, np.ndarray, int, np.ndarray]:
    """Return (early index, early native XY, late index, late native XY) in the registered grid.

    ``paths`` are time-ordered registered frames of one session in any filters.
    """
    n = len(paths)
    if n < 3:
        raise CalibrationError("COMET_NOT_FOUND", NOT_FOUND)
    with fits.open(paths[0], memmap=False) as hdul:
        shape = hdul[0].data.shape
    factor = max(1, math.ceil(max(shape) / LONG_EDGE))
    frames = [_without_sky(_binned(Path(p), factor)) for p in paths]
    # Put every filter and every transparency on the same stellar flux scale.
    with np.errstate(all="ignore"):
        ref = np.nanmedian(np.stack(frames), axis=0)
    finite = np.isfinite(ref)
    bright = finite & (ref > np.percentile(ref[finite], 99.7)) & (ref > 0)
    if bright.sum() < 10:
        raise CalibrationError("COMET_NOT_FOUND", NOT_FOUND)
    for i, f in enumerate(frames):
        with np.errstate(all="ignore"):
            k = float(np.nanmedian(f[bright] / ref[bright]))
        if not math.isfinite(k) or k <= 0:
            raise CalibrationError("COMET_NOT_FOUND", NOT_FOUND)
        frames[i] = f / k
    third = max(1, n // 3)
    early, late = _stack(frames[:third]), _stack(frames[-third:])
    diff = late - early
    valid = ndimage.binary_erosion(np.isfinite(diff), iterations=8)
    ds = ndimage.gaussian_filter(np.where(valid, diff, 0.0), 1.5)
    if valid.sum() < 100:
        raise CalibrationError("COMET_NOT_FOUND", NOT_FOUND)
    sigma = 1.4826 * float(np.median(np.abs(ds[valid] - np.median(ds[valid]))))
    if not sigma > 0:
        raise CalibrationError("COMET_NOT_FOUND", NOT_FOUND)
    pos = _blobs(ds, valid & (ds > SIGMA * sigma), factor)
    neg = _blobs(ds, valid & (ds < -SIGMA * sigma), factor)
    pos = sorted(pos, key=lambda b: -abs(b[0]))[:50]
    neg = sorted(neg, key=lambda b: -abs(b[0]))[:50]
    pairs = []
    for i, (ap, xp) in enumerate(pos):
        for j, (an, xn) in enumerate(neg):
            ratio = max(ap, -an) / min(ap, -an)
            # A star under changing seeing leaves a +/- residual at one position.
            if np.linalg.norm(xp - xn) >= max(MIN_SEPARATION, 1.5 * factor) and ratio <= 2:
                pairs.append((min(ap, -an), i, j))
    if not pairs:
        raise CalibrationError("COMET_NOT_FOUND", NOT_FOUND)
    pairs.sort(reverse=True)
    best, bi, bj = pairs[0]
    if any(s >= 0.5 * best and i != bi and j != bj for s, i, j in pairs[1:]):
        raise CalibrationError("COMET_NOT_FOUND", NOT_FOUND + " (several moving candidates)")
    t_early, t_late = float(np.mean(times[:third])), float(np.mean(times[-third:]))
    ia = int(np.argmin(np.abs(times[:third] - t_early)))
    ib = n - third + int(np.argmin(np.abs(times[-third:] - t_late)))
    a, b = neg[bj][1], pos[bi][1]
    v = (b - a) / max(t_late - t_early, 1e-9)
    # The blobs are trails through each third. Locate the nucleus in the
    # chosen frames against the opposite third, where its stars cancel.
    reach = 0.5 * np.linalg.norm(v) * (times[-1] - times[0]) / 3 + 4 * factor
    a = _single(frames[ia] - late, a + v * (times[ia] - t_early), reach, factor)
    b = _single(frames[ib] - early, b + v * (times[ib] - t_late), reach, factor)
    return ia, a, ib, b


def _single(image: np.ndarray, guess: np.ndarray, reach: float, scale: int) -> np.ndarray:
    smooth = ndimage.gaussian_filter(np.nan_to_num(image, nan=0.0), 1.0)
    yy, xx = np.indices(smooth.shape)
    gx, gy = (guess - (scale - 1) / 2) / scale
    inside = np.hypot(xx - gx, yy - gy) <= max(reach / scale, 3)
    y, x = np.unravel_index(np.argmax(np.where(inside, smooth, -np.inf)), smooth.shape)
    return np.array([x * scale + (scale - 1) / 2, y * scale + (scale - 1) / 2], dtype=np.float64)
