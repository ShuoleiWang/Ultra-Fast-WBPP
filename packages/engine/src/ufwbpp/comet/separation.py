"""Separate a comet from the stars on in-memory frames, without engine I/O.

Every frame of a band is given twice, resampled once from its calibrated
input: on the stellar reference grid and on the comet grid.  ``shift`` is the
track's ``shiftXY``: comet(u) = star(u - shift).  The comet model M lives on
the comet grid, the star layer L on the stellar grid; each is moved onto the
other grid only to be subtracted.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

ALGORITHM = "comet-separation-v1"
KAPPA = 3.0
PASSES = 3
CORE_UNMASKED_PX = 30.0
STAR_CORE_EXCLUDED_PX = 25.0
SCALE_APERTURE_PX = 120.0
SKY_ANNULUS_PX = (300.0, 350.0)
TAIL_WEDGE_DEG = 25.0
SCALE_LIMITS = (0.8, 1.25)
PLANE_BLOCK_PX = 64
TRAIL_BIN = 8
TRAIL_HALF_WIDTH_PX = 10.0
GATE_CONVERGENCE_SIGMA = 0.05
GATE_LAYER_SUM = 0.01
GATE_COMET_FLUX = 0.02
GATE_STAR_FLUX = 0.98
# Approximate effective wavelengths (nm) to choose the reddest filter.
_WAVELENGTH = {"U": 365, "B": 445, "G": 530, "V": 550, "R": 640, "HA": 656, "H": 656, "SII": 672, "S": 672,
               "I": 800, "OIII": 501, "O": 501, "L": 550, "CLEAR": 550}


@dataclass
class BandFrames:
    """Normalised frames of one filter, NaN where invalid."""

    star: np.ndarray  # (N, H, W) float32, stellar grid
    comet: np.ndarray  # (N, H, W) float32, comet grid
    shifts: np.ndarray  # (N, 2) shiftXY
    weights: np.ndarray  # (N,)


@dataclass
class SeparationResult:
    status: str
    comet: dict[str, np.ndarray]
    stars: dict[str, np.ndarray]
    gates: dict
    diagnostics: dict
    seconds: dict = field(default_factory=dict)


def reddest_band(bands: Sequence[str]) -> str | None:
    known = [(_WAVELENGTH[b.upper()], b) for b in bands if b.upper() in _WAVELENGTH]
    if len(bands) < 2 or not known:
        return None
    return max(known)[1]


# ---------------------------------------------------------------- resampling
def _cubic_weights(t: float) -> tuple[float, float, float, float]:
    t2, t3 = t * t, t * t * t
    return (
        0.5 * (-t3 + 2 * t2 - t),
        0.5 * (3 * t3 - 5 * t2 + 2),
        0.5 * (-3 * t3 + 4 * t2 + t),
        0.5 * (t3 - t2),
    )


def _shift_axis(image: np.ndarray, d: float, axis: int) -> np.ndarray:
    """out[x] = image[x - d] along ``axis`` (Catmull-Rom), NaN outside."""
    n = image.shape[axis]
    out = np.full(image.shape, np.nan, np.float32)
    i = math.floor(d)
    f = d - i
    if abs(f) < 1e-6:
        taps, base = ((1.0, 0),), -i
    else:
        # p = x - d = x - i - f; b = floor(p) = x - i - 1; t = p - b = 1 - f.
        w = _cubic_weights(1.0 - f)
        taps, base = tuple((w[k], k - 1) for k in range(4)), -i - 1
    lo = max(0, -min(base + o for _, o in taps))
    hi = min(n, n - max(base + o for _, o in taps))
    if hi <= lo:
        return out

    def view(a, start, stop):
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(start, stop)
        return a[tuple(sl)]

    target = view(out, lo, hi)
    target[...] = 0
    for weight, o in taps:
        target += np.float32(weight) * view(image, lo + base + o, hi + base + o)
    return out


def shift_image(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """out(x, y) = image(x - dx, y - dy)."""
    return _shift_axis(_shift_axis(image.astype(np.float32, copy=False), dx, 1), dy, 0)


def shift_mask(mask: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Every pixel the shifted mask touches (both neighbouring integer shifts)."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    for ix in {math.floor(dx), math.ceil(dx)}:
        for iy in {math.floor(dy), math.ceil(dy)}:
            ys, ye = max(0, iy), min(h, h + iy)
            xs, xe = max(0, ix), min(w, w + ix)
            if ye > ys and xe > xs:
                out[ys:ye, xs:xe] |= mask[ys - iy:ye - iy, xs - ix:xe - ix]
    return out


# ---------------------------------------------------------------- statistics
def _median0(x: np.ndarray, count: np.ndarray) -> np.ndarray:
    s = np.sort(x, axis=0)  # NaN sorts last
    c = np.maximum(count, 1)
    lo = ((c - 1) // 2)[None]
    hi = (c // 2)[None]
    m = 0.5 * (np.take_along_axis(s, lo, 0)[0] + np.take_along_axis(s, hi, 0)[0])
    return np.where(count > 0, m, np.nan).astype(np.float32)


def clipped_mean(
    stack: np.ndarray,
    weights: np.ndarray,
    sigma_floor: float,
    *,
    valid: np.ndarray | None = None,
    threads: int = 4,
    rows: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted κ-σ (MAD about the median) clipped mean; median when n ≤ 5."""
    n, h, w = stack.shape
    weights = np.asarray(weights, np.float32)
    out = np.empty((h, w), np.float32)
    used = np.empty((h, w), np.int16)

    def work(y0):
        y1 = min(h, y0 + rows)
        x = stack[:, y0:y1]
        if valid is not None:
            x = np.where(valid[:, y0:y1], x, np.nan)
        ok = np.isfinite(x) & (weights[:, None, None] > 0)
        x = np.where(ok, x, np.nan)
        cnt = ok.sum(0)
        med = _median0(x, cnt)
        if n <= 5:
            out[y0:y1], used[y0:y1] = med, cnt
            return
        mad = 1.4826 * _median0(np.abs(x - med), cnt)
        sig = np.maximum(mad, np.float32(sigma_floor))
        keep = ok & (np.abs(x - med) <= KAPPA * sig)
        wk = np.where(keep, weights[:, None, None], 0)
        sw = wk.sum(0)
        m = np.where(sw > 0, (wk * np.nan_to_num(x)).sum(0) / np.where(sw > 0, sw, 1), np.nan)
        out[y0:y1], used[y0:y1] = m, keep.sum(0)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(work, range(0, h, rows)))
    return out, used


def frame_sigma(image: np.ndarray) -> float:
    """Pixel-to-pixel noise from horizontal differences (robust to gradients)."""
    d = np.diff(image[::4, ::2], axis=1)
    d = d[np.isfinite(d)]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2)) if d.size else float("nan")


def blank_sigma(image: np.ndarray, valid: np.ndarray, block: int = 64) -> float:
    """Median over blocks of the block MAD sigma (blank blocks dominate)."""
    h, w = image.shape
    hb, wb = h // block, w // block
    if hb == 0 or wb == 0:
        a = image[valid]
        return float(1.4826 * np.median(np.abs(a - np.median(a))))
    a = np.where(valid, image, np.nan)[: hb * block, : wb * block]
    a = a.reshape(hb, block, wb, block).transpose(0, 2, 1, 3).reshape(hb * wb, -1)
    a = a[np.isfinite(a).mean(1) > 0.8]
    med = np.nanmedian(a, 1)
    return float(1.4826 * np.median(np.nanmedian(np.abs(a - med[:, None]), 1)))


def hp_background(image: np.ndarray) -> np.ndarray:
    """≈44-px background: 4×4 block means, 11×11 median, bilinear back."""
    h, w = image.shape
    h4, w4 = max(1, h // 4), max(1, w // 4)
    small = image[: h4 * 4, : w4 * 4].reshape(h4, 4, w4, 4).mean((1, 3))
    small = ndimage.median_filter(small, size=11, mode="nearest")
    yi = np.clip((np.arange(h) + 0.5) / 4 - 0.5, 0, h4 - 1)
    xi = np.clip((np.arange(w) + 0.5) / 4 - 0.5, 0, w4 - 1)
    y0 = np.floor(yi).astype(int)
    x0 = np.floor(xi).astype(int)
    y1, x1 = np.minimum(y0 + 1, h4 - 1), np.minimum(x0 + 1, w4 - 1)
    fy, fx = (yi - y0)[:, None].astype(np.float32), (xi - x0)[None].astype(np.float32)
    top = small[y0][:, x0] * (1 - fx) + small[y0][:, x1] * fx
    bot = small[y1][:, x0] * (1 - fx) + small[y1][:, x1] * fx
    return (top * (1 - fy) + bot * fy).astype(np.float32)


def seg_dist(x, y, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    den = float(ab @ ab)
    t = 0.0 if den == 0 else np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / den, 0, 1)
    return np.hypot(x - (a[0] + t * ab[0]), y - (a[1] + t * ab[1]))


def aperture(image, x, y, r, sky: tuple[float, float] | None = None, sky_valid=None):
    """Background-subtracted aperture sum (sky = median of the annulus)."""
    h, w = image.shape
    R = int(math.ceil(max(r, sky[1] if sky else r))) + 1
    y0, y1, x0, x1 = max(0, int(y) - R), min(h, int(y) + R + 1), max(0, int(x) - R), min(w, int(x) + R + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(xx - x, yy - y)
    cut = image[y0:y1, x0:x1]
    fin = np.isfinite(cut)
    ap = (rr < r) & fin
    total = float(cut[ap].sum())
    if sky is None:
        return total
    ann = (rr >= sky[0]) & (rr <= sky[1]) & fin
    if sky_valid is not None:
        ann &= sky_valid[y0:y1, x0:x1]
    return total - ap.sum() * float(np.median(cut[ann])) if ann.any() else float("nan")


def _gauss_template(sigma: float, half: int) -> np.ndarray:
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    t = np.exp(-0.5 * (xx**2 + yy**2) / sigma**2)
    return (t / t.sum()).ravel()


def _template_rss(cuts: np.ndarray, template: np.ndarray) -> np.ndarray:
    X = np.stack([template, np.ones_like(template)], 1)
    beta = np.linalg.lstsq(X, cuts.T, rcond=None)[0]
    return ((cuts - (X @ beta).T) ** 2).sum(1)


def _cutouts(image, ys, xs, half):
    oy, ox = np.mgrid[-half:half + 1, -half:half + 1]
    return image[ys[:, None, None] + oy[None], xs[:, None, None] + ox[None]].reshape(len(ys), -1).astype(np.float64)


def _moment_fwhm(cut: np.ndarray) -> float:
    half = cut.shape[0] // 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    c = cut - np.median(cut[np.hypot(xx, yy) > half - 2])
    c = np.where((np.hypot(xx, yy) <= half - 2) & (c > 0), c, 0)
    s = c.sum()
    if s <= 0:
        return float("nan")
    mx, my = (c * xx).sum() / s, (c * yy).sum() / s
    var = (c * ((xx - mx) ** 2 + (yy - my) ** 2)).sum() / s / 2
    return float(2.3548 * math.sqrt(var)) if var > 0 else float("nan")


def _label_medians(values: np.ndarray, labels: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel count and median of ``values`` for labels 1..count (only labelled pixels are sorted)."""
    where = np.flatnonzero(labels)
    lab = labels.ravel()[where]
    val = values.ravel()[where].astype(np.float64)
    order = np.lexsort((val, lab))
    lab, val = lab[order], val[order]
    n = np.bincount(lab, minlength=count + 1)[1:]
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    lo = start + np.maximum(n - 1, 0) // 2
    hi = start + n // 2
    med = np.zeros(count)
    ok = n > 0
    med[ok] = 0.5 * (val[lo[ok]] + val[hi[ok]])
    return n, med


# ---------------------------------------------------------------- star layer
def star_layer(
    S: Mapping[str, np.ndarray],
    segment: tuple[np.ndarray, np.ndarray],
    red: str | None,
    fwhm: float | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """One footprint list for every band: ring-background, feathered, 0 elsewhere."""
    bands = sorted(S)
    h, w = next(iter(S.values())).shape
    valid = np.ones((h, w), bool)
    for b in bands:
        valid &= np.isfinite(S[b])
    hp, sig = {}, {}
    for b in bands:
        filled = np.where(valid, S[b], np.nanmedian(S[b][valid][::7])).astype(np.float32)
        hp[b] = filled - hp_background(filled)
        hp[b][~valid] = 0
        sig[b] = blank_sigma(hp[b], valid)
    wk = {b: 1.0 / sig[b] ** 2 for b in bands}
    D = (sum(wk[b] * hp[b] for b in bands) / sum(wk.values())).astype(np.float32)
    if fwhm is None:
        Dt = ndimage.gaussian_filter(D, 1.5)
        st = blank_sigma(Dt, valid)
        pk = (Dt == ndimage.maximum_filter(Dt, 15)) & (Dt > 50 * st) & valid
        ys, xs = np.nonzero(pk)
        ok = (ys > 13) & (ys < h - 14) & (xs > 13) & (xs < w - 14)
        ok &= seg_dist(xs, ys, *segment) > 300
        ys, xs = ys[ok], xs[ok]
        order = np.argsort(-Dt[ys, xs])[:80]
        values = [_moment_fwhm(D[y - 12:y + 13, x - 12:x + 13]) for y, x in zip(ys[order], xs[order])]
        values = [v for v in values if np.isfinite(v)]
        fwhm = float(np.median(values)) if values else 3.0
    sp = fwhm / 2.3548
    DG = ndimage.gaussian_filter(D, sp)
    sD = blank_sigma(DG, valid)
    seeds = (DG == ndimage.maximum_filter(DG, 5)) & (DG >= 4.5 * sD) & valid
    lab0, n0 = ndimage.label((DG >= 1.5 * sD) & valid)
    has = np.zeros(n0 + 1, bool)
    has[lab0[seeds]] = True
    has[0] = False
    rr = max(1, int(round(0.5 * fwhm)))
    yk, xk = np.mgrid[-rr:rr + 1, -rr:rr + 1]
    foot = ndimage.binary_dilation(has[lab0], structure=(xk**2 + yk**2) <= rr * rr) & valid
    del lab0
    lab, n = ndimage.label(foot)
    sy, sx = np.nonzero(seeds)
    sl, sv = lab[sy, sx], DG[sy, sx]
    nseed = np.bincount(sl, minlength=n + 1)
    order = np.lexsort((-sv, sl))
    first = np.ones(len(order), bool)
    first[1:] = sl[order][1:] != sl[order][:-1]
    bi = order[first]
    by, bx, bl, bv = sy[bi], sx[bi], sl[bi], sv[bi]
    keep = np.zeros(n + 1, bool)
    keep[bl] = True
    # Hot-pixel residue: a template narrower than 0.6 × stellar fits better.
    half = 6
    inb = (by >= half) & (by < h - half) & (bx >= half) & (bx < w - half)
    cuts = _cutouts(D, by[inb], bx[inb], half)
    sig_raw = blank_sigma(D, valid)
    r_star = _template_rss(cuts, _gauss_template(sp, half))
    r_narrow = _template_rss(cuts, _gauss_template(0.45 * sp, half))
    r_broad = _template_rss(cuts, _gauss_template(1.8 * sp, half))
    hot = np.zeros(len(bl), bool)
    hot[inb] = (r_star - r_narrow) / sig_raw**2 > 9.0
    point = np.zeros(len(bl), bool)
    point[inb] = (r_star <= r_narrow) & (r_star <= r_broad)
    keep[bl[hot]] = False
    # Near the head's track: keep only point-like sources with a red counterpart.
    zone_radius = max(150.0, 10.0 * fwhm)
    dseg = seg_dist(bx.astype(float), by.astype(float), *segment)
    zone = np.where((dseg < zone_radius) & ~hot)[0]
    red_ok = np.ones(len(bl), bool)
    if red is not None and zone.size:
        RG = ndimage.gaussian_filter(hp[red], sp)
        sR = blank_sigma(RG, valid)
        mx = ndimage.maximum_filter(RG, 5)
        red_ok[zone] = mx[by[zone], bx[zone]] / sR >= 4.0
        del RG, mx
    zone_keep = point[zone] & red_ok[zone]
    keep[bl[zone]] = zone_keep
    # Line-like footprints (satellite trails that survived the clip) are no stars.
    fy, fx = np.nonzero(lab)
    fl = lab[fy, fx]
    npx = np.maximum(np.bincount(fl, minlength=n + 1), 1).astype(np.float64)
    mx, my = np.bincount(fl, fx, n + 1) / npx, np.bincount(fl, fy, n + 1) / npx
    cxx = np.bincount(fl, fx.astype(np.float64) ** 2, n + 1) / npx - mx**2
    cyy = np.bincount(fl, fy.astype(np.float64) ** 2, n + 1) / npx - my**2
    cxy = np.bincount(fl, fx.astype(np.float64) * fy, n + 1) / npx - mx * my
    del fy, fx, fl
    root = np.sqrt(np.maximum(0.25 * (cxx - cyy) ** 2 + cxy**2, 0))
    major = np.sqrt(np.maximum(0.5 * (cxx + cyy) + root, 0))
    minor = np.sqrt(np.maximum(0.5 * (cxx + cyy) - root, 0))
    line = (4 * major >= max(40.0, 6 * fwhm)) & (major >= 6 * np.maximum(minor, 0.5))
    line[0] = False
    line_dropped = int(np.sum(line & keep))
    keep &= ~line
    line_pixels = line[lab]
    footk = keep[lab]
    newid = np.zeros(n + 1, np.int32)
    kid = np.where(keep)[0]
    newid[kid] = np.arange(1, len(kid) + 1)
    labk = newid[lab]
    nk = len(kid)
    m = keep[bl]
    seed_xy = np.zeros((nk, 2))
    seed_sig = np.zeros(nk)
    seed_xy[newid[bl[m]] - 1] = np.stack([bx[m], by[m]], 1)
    seed_sig[newid[bl[m]] - 1] = bv[m] / sD
    dist, inds = ndimage.distance_transform_edt(~footk, return_indices=True)
    ringlab = np.where((dist >= 3) & (dist <= 8), labk[inds[0], inds[1]], 0)
    del dist, inds
    feather = np.clip(ndimage.distance_transform_edt(footk) / 4.0, 0, 1).astype(np.float32)
    layers = {}
    for b in bands:
        Sf = np.nan_to_num(S[b]).astype(np.float32)
        cnt, bg = _label_medians(Sf, np.where(np.isfinite(S[b]), ringlab, 0), nk)
        fallback = (Sf - hp[b])[seed_xy[:, 1].astype(int), seed_xy[:, 0].astype(int)] if nk else np.zeros(0)
        bg = np.where(cnt >= 10, bg, fallback)
        bgl = np.concatenate([[0.0], bg]).astype(np.float32)
        layers[b] = np.where(footk, (Sf - bgl[labk]) * feather, 0).astype(np.float32)
    info = dict(
        fwhmPixels=fwhm,
        detectionSigma=sD,
        seeds=int(len(sy)),
        footprintsDetected=int(len(bl)),
        sources=int(nk),
        multiSeedSources=int(np.sum(nseed[kid] > 1)),
        hotDropped=int(hot.sum()),
        zoneRadiusPixels=zone_radius,
        zoneSources=int(zone.size),
        zoneKept=int(zone_keep.sum()),
        lineLikeDropped=line_dropped,
        redBand=red,
        footprintFraction=float(footk.mean()),
    )
    info["_seed_xy"], info["_seed_sig"], info["_nseed"] = seed_xy, seed_sig, nseed[kid]
    info["_line_pixels"] = line_pixels
    return layers, footk, info


# ---------------------------------------------------------------- satellite trails
def detect_lines(residual: np.ndarray, exclude: np.ndarray, *, max_lines: int = 3) -> list[dict]:
    """Straight > 3σ features on an 8×-binned residual (NumPy Hough)."""
    h, w = residual.shape
    b = TRAIL_BIN
    hb, wb = h // b, w // b
    if hb < 8 or wb < 8:
        return []
    r = np.where(exclude, np.nan, residual)[: hb * b, : wb * b].reshape(hb, b, wb, b)
    with np.errstate(all="ignore"):
        binned = np.nanmean(r, axis=(1, 3))
    fin = np.isfinite(binned)
    if fin.sum() < 100:
        return []
    med = np.median(binned[fin])
    s = 1.4826 * np.median(np.abs(binned[fin] - med))
    hit = fin & (binned - med > 3 * s)
    ys, xs = np.nonzero(hit)
    if ys.size < 10:
        return []
    thetas = np.radians(np.arange(0.0, 180.0, 0.5))
    cos, sin = np.cos(thetas), np.sin(thetas)
    diag = int(math.hypot(hb, wb)) + 2
    found = []
    alive = np.ones(ys.size, bool)
    for _ in range(max_lines):
        if alive.sum() < 10:
            break
        rho = np.rint(xs[alive, None] * cos[None] + ys[alive, None] * sin[None]).astype(np.int64) + diag
        flat = (np.arange(len(thetas))[None] * (2 * diag + 1) + rho).ravel()
        acc = np.bincount(flat, minlength=len(thetas) * (2 * diag + 1)).reshape(len(thetas), -1)
        # A trail wider than a bin splits its votes over neighbouring ρ cells: count three together.
        acc = acc + np.roll(acc, 1, 1) + np.roll(acc, -1, 1)
        k, j = np.unravel_index(int(np.argmax(acc)), acc.shape)
        votes = int(acc[k, j])
        # Length, not frame size, decides: a trail may cross only a corner (≥ 200 px, 25 bins).
        if votes < 25:
            break
        proj = xs * cos[k] + ys * sin[k] - (j - diag)
        near = alive & (np.abs(proj) <= 1.5)
        weight = np.clip(binned[ys[near], xs[near]] - med, 0, None)
        rho0 = (j - diag) + float(np.sum(weight * proj[near]) / max(np.sum(weight), 1e-12))
        dist = np.abs(proj - (rho0 - (j - diag)))
        band = fin & (np.abs(np.arange(wb)[None] * cos[k] + np.arange(hb)[:, None] * sin[k] - rho0) <= 0.75)
        t_hit = xs[near] * -sin[k] + ys[near] * cos[k]
        t_band = np.arange(wb)[None] * -sin[k] + np.arange(hb)[:, None] * cos[k]
        along = 0.0
        if near.any():
            # The densest run of hits (gaps ≤ 5 bins) is the trail; stray noise hits extend nothing.
            t = np.sort(t_hit)
            cut = np.flatnonzero(np.diff(t) > 5)
            starts, ends = np.r_[0, cut + 1], np.r_[cut, t.size - 1]
            m = int(np.argmax(ends - starts))
            lo, hi = t[starts[m]], t[ends[m]]
            band &= (t_band >= lo) & (t_band <= hi)
            along = float(hi - lo)
        # Contrast over the whole segment, not only its hits: noise alignments fail here.
        contrast = float((np.median(binned[band]) - med) / s) if band.any() else 0.0
        alive &= dist > 2
        if contrast < 3.0 or along < 25:
            continue
        # Normal form in native pixels: x cosθ + y sinθ = ρ (binned centres at b·i + (b−1)/2).
        found.append(dict(
            thetaDeg=float(np.degrees(thetas[k])),
            rhoPixels=float(b * rho0 + (b - 1) / 2 * (cos[k] + sin[k])),
            votes=votes,
            contrastSigma=contrast,
        ))
    return found


def line_mask(shape, line: dict, dx: float = 0.0, dy: float = 0.0, half: float = TRAIL_HALF_WIDTH_PX):
    t = math.radians(line["thetaDeg"])
    rho = line["rhoPixels"] + dx * math.cos(t) + dy * math.sin(t)
    yy, xx = np.ogrid[0:shape[0], 0:shape[1]]
    return np.abs(xx * math.cos(t) + yy * math.sin(t) - rho) <= half


# ---------------------------------------------------------------- the separation
def _parallel(fn, items, threads):
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(fn, items))


def _tail_angle(M: np.ndarray, origin) -> float:
    """Direction (deg, array axes) of the brightest sector at 150–400 px."""
    h, w = M.shape
    x0, y0 = origin
    R = 400
    ys, ye, xs, xe = max(0, int(y0) - R), min(h, int(y0) + R + 1), max(0, int(x0) - R), min(w, int(x0) + R + 1)
    yy, xx = np.mgrid[ys:ye, xs:xe]
    r = np.hypot(xx - x0, yy - y0)
    a = np.degrees(np.arctan2(yy - y0, xx - x0))
    sel = (r >= 150) & (r <= R) & np.isfinite(M[ys:ye, xs:xe])
    bins = ((a[sel] + 180) // 10).astype(int) % 36
    v = M[ys:ye, xs:xe][sel]
    med = np.array([np.median(v[bins == k]) if np.any(bins == k) else -np.inf for k in range(36)])
    return float(np.argmax(med) * 10 - 180 + 5)


def _sky_annulus(shape, origin, tail_deg):
    h, w = shape
    x0, y0 = origin
    yy, xx = np.ogrid[0:h, 0:w]
    ang = np.degrees(np.arctan2(yy - y0, xx - x0))
    dang = np.abs((ang - tail_deg + 180) % 360 - 180)
    return dang > TAIL_WEDGE_DEG


def _plane(residual: np.ndarray, exclude: np.ndarray) -> tuple[float, float, float]:
    h, w = residual.shape
    b = PLANE_BLOCK_PX
    hb, wb = h // b, w // b
    r = np.where(exclude, np.nan, residual)[: hb * b, : wb * b].reshape(hb, b, wb, b).transpose(0, 2, 1, 3)
    r = r.reshape(hb, wb, -1)
    frac = np.isfinite(r).mean(2)
    with np.errstate(all="ignore"):
        med = np.nanmedian(r, 2)
    yy, xx = np.mgrid[0:hb, 0:wb]
    ok = (frac > 0.5) & np.isfinite(med)
    x, y, z = (xx[ok] + 0.5) * b - 0.5, (yy[ok] + 0.5) * b - 0.5, med[ok]
    if z.size < 6:
        return 0.0, 0.0, 0.0
    use = np.ones(z.size, bool)
    for _ in range(6):
        A = np.stack([np.ones(use.sum()), x[use], y[use]], 1)
        c = np.linalg.lstsq(A, z[use], rcond=None)[0]
        res = z - (c[0] + c[1] * x + c[2] * y)
        s = 1.4826 * np.median(np.abs(res[use]))
        new = np.abs(res) <= 3 * max(s, 1e-12)
        if (new == use).all():
            break
        use = new
    return float(c[0]), float(c[1]), float(c[2])


def separate(
    bands: Mapping[str, BandFrames],
    origin: tuple[float, float],
    *,
    threads: int = 4,
    detect_trails: bool = True,
    log=None,
) -> SeparationResult:
    """Three passes of star stack → star layer → comet model; then the gates."""
    import time

    clock = {"start": time.perf_counter()}
    seconds: dict[str, float] = {}

    def mark(name):
        now = time.perf_counter()
        seconds[name] = seconds.get(name, 0.0) + now - clock["start"]
        clock["start"] = now
        if log:
            log(f"{name} {seconds[name]:.1f}s")

    names = sorted(bands)
    red = reddest_band(names)
    any_band = bands[names[0]]
    h, w = any_band.star.shape[1:]
    ox, oy = origin
    margin = SKY_ANNULUS_PX[1] + 10
    if not (margin <= ox <= w - 1 - margin and margin <= oy <= h - 1 - margin):
        raise ValueError(f"the {margin:.0f}-px sky annulus round the head leaves the frame")
    if any(len(bands[b].star) < 2 for b in names):
        raise ValueError("every filter needs two or more frames")
    heads = {b: np.array([ox, oy])[None] - bands[b].shifts for b in names}
    all_heads = np.concatenate(list(heads.values()))
    centre = all_heads.mean(0)
    far = np.argmax(np.hypot(*(all_heads - centre).T))
    other = np.argmax(np.hypot(*(all_heads - all_heads[far]).T))
    segment = (all_heads[far], all_heads[other])
    weights = {b: np.asarray(bands[b].weights, np.float64).copy() for b in names}
    sigma = {b: np.array([frame_sigma(f) for f in bands[b].star]) for b in names}
    floor = {b: float(np.nanmedian(sigma[b])) for b in names}
    yy, xx = np.ogrid[0:h, 0:w]
    near_origin = np.hypot(xx - ox, yy - oy) < CORE_UNMASKED_PX
    M = {}
    for b in names:
        M[b], _ = clipped_mean(bands[b].comet, weights[b], floor[b], threads=threads)
    mark("initialModel")
    diagnostics: dict = dict(algorithm=ALGORITHM, passes=[], redBand=red, frames={})
    mask = None
    L: dict[str, np.ndarray] = {}
    S: dict[str, np.ndarray] = {}
    fwhm = None
    scales = {b: np.ones(len(weights[b])) for b in names}
    planes = {b: [None] * len(weights[b]) for b in names}
    trails = {b: [[] for _ in weights[b]] for b in names}
    convergence = {}
    tail = None

    def model_in_star(b, i):
        dx, dy = bands[b].shifts[i]
        return shift_image(np.nan_to_num(M[b]), -dx, -dy)

    for it in range(PASSES):
        # a. star stacks
        for b in names:
            bf = bands[b]

            def residual(i, b=b, bf=bf):
                r = bf.star[i] - model_in_star(b, i)
                hx, hy = heads[b][i]
                y0, y1 = max(0, int(hy) - 26), min(h, int(hy) + 27)
                x0, x1 = max(0, int(hx) - 26), min(w, int(hx) + 27)
                cy, cx = np.ogrid[y0:y1, x0:x1]
                core = np.hypot(cx - hx, cy - hy) <= STAR_CORE_EXCLUDED_PX
                r[y0:y1, x0:x1][core] = np.nan
                return r

            K = np.stack(_parallel(residual, range(len(bf.star)), threads))
            S[b], _ = clipped_mean(K, weights[b], floor[b], threads=threads)
            del K
        mark("starStacks")
        # b. star layer
        L, foot, layer_info = star_layer(S, segment, red, fwhm)
        fwhm = layer_info["fwhmPixels"]
        if mask is None or it < 2:
            # Line-like footprints are masked like the stars: a trail moves with its frame.
            mask = ndimage.binary_dilation(foot | layer_info["_line_pixels"], iterations=2)
        mark("starLayer")
        # c. comet model
        record = dict(pass_=it + 1, layer={k: v for k, v in layer_info.items() if not k.startswith("_")})
        for b in names:
            bf = bands[b]

            def comet_residual(i, bf=bf, b=b):
                dx, dy = bf.shifts[i]
                r = bf.comet[i] - shift_image(L[b], dx, dy)
                r[shift_mask(mask, dx, dy) & ~near_origin] = np.nan
                return r

            K = np.stack(_parallel(comet_residual, range(len(bf.comet)), threads))
            new, used = clipped_mean(K, weights[b], floor[b], threads=threads)
            del K
            low = used < 2
            if low.any():
                rows = np.nonzero(low.any(1))[0]
                sub, _ = clipped_mean(
                    np.stack([bf.comet[i][rows] - shift_image(L[b], *bf.shifts[i])[rows] for i in range(len(bf.comet))]),
                    weights[b], floor[b], threads=threads,
                )
                new[rows] = np.where(low[rows], sub, new[rows])
            both = np.isfinite(new) & np.isfinite(M[b])
            noise = blank_sigma(new - ndimage.uniform_filter(np.nan_to_num(new), 9), np.isfinite(new))
            change = float(np.sqrt(np.mean((new[both] - M[b][both]) ** 2)))
            convergence[b] = change / noise if noise > 0 else float("inf")
            record.setdefault("convergenceSigma", {})[b] = convergence[b]
            record.setdefault("lowCoverageFraction", {})[b] = float(low.mean())
            M[b] = new
        mark("cometModels")
        diagnostics["passes"].append(record)
        if it == 0:
            tail = _tail_angle(M[names[0]], origin)
            sky_ok = _sky_annulus((h, w), origin, tail)
            for b in names:
                bf = bands[b]
                a = np.zeros(len(bf.comet))
                Mb = np.nan_to_num(M[b])
                m_ap = aperture(Mb, ox, oy, SCALE_APERTURE_PX, SKY_ANNULUS_PX, sky_ok)
                for i in range(len(bf.comet)):
                    dx, dy = bf.shifts[i]
                    d = bf.comet[i] - shift_image(L[b], dx, dy)
                    a[i] = aperture(d, ox, oy, SCALE_APERTURE_PX, SKY_ANNULUS_PX, sky_ok) / m_ap
                good = np.isfinite(a) & (weights[b] > 0)
                a_norm = a / (np.sum(weights[b][good] * a[good]) / np.sum(weights[b][good]))
                out = ~np.isfinite(a_norm) | (a_norm < SCALE_LIMITS[0]) | (a_norm > SCALE_LIMITS[1])
                a_norm[out] = 1.0
                weights[b][out] = 0.0
                scales[b] = a_norm

                def apply(i, b=b, bf=bf):
                    s = np.float32(scales[b][i])
                    bf.star[i] /= s
                    bf.comet[i] /= s
                    dx, dy = bf.shifts[i]
                    res = bf.star[i] - L[b] - model_in_star(b, i)
                    hx, hy = heads[b][i]
                    excl = mask | (np.hypot(xx - hx, yy - hy) < 2 * SCALE_APERTURE_PX)
                    c0, cx, cy = _plane(res, excl)
                    plane = (c0 + cx * xx + cy * yy).astype(np.float32)
                    bf.star[i] -= plane
                    bf.comet[i] -= plane - np.float32(cx * dx + cy * dy)
                    planes[b][i] = [c0, cx, cy]
                    lines = []
                    if detect_trails:
                        res -= plane
                        found = detect_lines(res, excl | ~np.isfinite(res))
                        for line in found:
                            t = math.radians(line["thetaDeg"])
                            dist = abs(hx * math.cos(t) + hy * math.sin(t) - line["rhoPixels"])
                            along = abs(((line["thetaDeg"] + 90) - tail + 90) % 180 - 90)
                            line["tailLike"] = bool(along < 15 and dist < 300)
                            if not line["tailLike"]:
                                bf.star[i][line_mask((h, w), line)] = np.nan
                                bf.comet[i][line_mask((h, w), line, dx, dy)] = np.nan
                            lines.append(line)
                    trails[b][i] = lines

                _parallel(apply, range(len(bf.comet)), threads)
                sigma[b] = sigma[b] / scales[b]
                floor[b] = float(np.nanmedian(sigma[b]))
            mark("scaleAndPlanes")
    diagnostics["tailAngleDeg"] = tail
    diagnostics["stellarFwhmPixels"] = fwhm
    for b in names:
        diagnostics["frames"][b] = [
            dict(scale=float(scales[b][i]), weight=float(weights[b][i]), plane=planes[b][i], trails=trails[b][i])
            for i in range(len(weights[b]))
        ]
    gates = _gates(bands, M, L, layer_info, weights, floor, convergence, origin, heads, segment, sky_ok, threads)
    mark("gates")
    status = "PASS" if all(g["status"] == "PASS" for g in gates.values()) else "FAIL"
    return SeparationResult(status, M, L, gates, diagnostics, seconds)


def _weighted_mean(stack: np.ndarray, weights: np.ndarray) -> np.ndarray:
    total = np.zeros(stack.shape[1:], np.float64)
    norm = np.zeros(stack.shape[1:], np.float64)
    for frame, weight in zip(stack, weights):
        if weight > 0:
            ok = np.isfinite(frame)
            total += np.where(ok, frame, 0) * weight
            norm += ok * weight
    with np.errstate(invalid="ignore", divide="ignore"):
        return (total / norm).astype(np.float32)


def _gates(bands, M, L, layer_info, weights, floor, convergence, origin, heads, segment, sky_ok, threads):
    names = sorted(bands)
    ox, oy = origin
    h, w = M[names[0]].shape
    gates = {}
    worst = max(convergence.values())
    gates["convergence"] = dict(
        status="PASS" if worst < GATE_CONVERGENCE_SIGMA else "FAIL",
        limitSigma=GATE_CONVERGENCE_SIGMA,
        lastPassSigma=convergence,
    )
    # The moving head appears once per frame position: a clipped stack would reject it,
    # so the layer sum is compared with the plain weighted mean of the same frames.
    plain_mean = {b: _weighted_mean(bands[b].star, weights[b]) for b in names}
    plain = {b: clipped_mean(bands[b].star, weights[b], floor[b], threads=threads)[0] for b in names}
    # Ten 200-px boxes: the mean head position and the nine brightest isolated layer stars.
    seed_xy, seed_sig, nseed = layer_info["_seed_xy"], layer_info["_seed_sig"], layer_info["_nseed"]
    inside = (seed_xy[:, 0] > 120) & (seed_xy[:, 0] < w - 121) & (seed_xy[:, 1] > 120) & (seed_xy[:, 1] < h - 121)
    bright = np.where(inside & (nseed == 1))[0]
    bright = bright[np.argsort(-seed_sig[bright])]
    centre = np.concatenate([heads[b] for b in names]).mean(0)
    boxes = [tuple(centre)]
    for j in bright:
        if all(max(abs(seed_xy[j][0] - c[0]), abs(seed_xy[j][1] - c[1])) > 200 for c in boxes):
            boxes.append(tuple(seed_xy[j]))
        if len(boxes) == 10:
            break
    ratios = {}
    for b in names:
        bf = bands[b]
        wsum = 0.0
        mean_model = np.zeros((h, w), np.float32)
        for i in range(len(bf.star)):
            if weights[b][i] > 0:
                mean_model += np.float32(weights[b][i]) * np.nan_to_num(
                    shift_image(np.nan_to_num(M[b]), -bf.shifts[i][0], -bf.shifts[i][1]))
                wsum += weights[b][i]
        mean_model /= np.float32(wsum)
        layers = mean_model + L[b]
        values = []
        for cx, cy in boxes:
            x0, y0 = int(round(cx)) - 100, int(round(cy)) - 100
            x0, y0 = min(max(0, x0), w - 200), min(max(0, y0), h - 200)
            p = plain_mean[b][y0:y0 + 200, x0:x0 + 200]
            q = layers[y0:y0 + 200, x0:x0 + 200]
            ok = np.isfinite(p) & np.isfinite(q)
            values.append(float(q[ok].sum() / p[ok].sum()))
        ratios[b] = values
    dev = max(abs(v - 1) for vals in ratios.values() for v in vals)
    gates["layerSum"] = dict(
        status="PASS" if dev <= GATE_LAYER_SUM else "FAIL",
        limit=GATE_LAYER_SUM,
        boxesXY=[[float(x), float(y)] for x, y in boxes],
        ratios=ratios,
    )
    flux = {}
    ok_all = True
    for b in names:
        bf = bands[b]
        flux[b] = {}
        for r in (30, 100):
            model = aperture(np.nan_to_num(M[b]), ox, oy, r, SKY_ANNULUS_PX, sky_ok)
            per = []
            for i in range(len(bf.comet)):
                if weights[b][i] > 0:
                    d = bf.comet[i] - shift_image(L[b], *bf.shifts[i])
                    per.append(aperture(d, ox, oy, r, SKY_ANNULUS_PX, sky_ok))
            ratio = model / float(np.median(per))
            ok_all &= abs(ratio - 1) <= GATE_COMET_FLUX
            flux[b][str(r)] = dict(model=model, framesMedian=float(np.median(per)), ratio=ratio)
    gates["cometFlux"] = dict(status="PASS" if ok_all else "FAIL", limit=GATE_COMET_FLUX, radii=flux)
    far = seg_dist(seed_xy[:, 0], seed_xy[:, 1], *segment) > 2 * layer_info["zoneRadiusPixels"]
    edge = (seed_xy[:, 0] > 40) & (seed_xy[:, 0] < w - 41) & (seed_xy[:, 1] > 40) & (seed_xy[:, 1] < h - 41)
    cand = np.where((nseed == 1) & far & edge)[0]
    cand = cand[np.argsort(-seed_sig[cand])][:50]
    star_ratio = {}
    for b in names:
        vals = []
        for j in cand:
            x, y = seed_xy[j]
            s = aperture(plain[b], x, y, 15, (20, 30))
            if s > 0:
                vals.append(aperture(L[b], x, y, 15) / s)
        star_ratio[b] = dict(median=float(np.median(vals)) if vals else float("nan"), stars=len(vals))
    ok = all(v["stars"] >= 5 and v["median"] >= GATE_STAR_FLUX for v in star_ratio.values())
    gates["starFlux"] = dict(status="PASS" if ok else "FAIL", limit=GATE_STAR_FLUX, ratios=star_ratio)
    return gates
