"""A local comet track in the *stellar reference* pixel grid, from two seeds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ..image_io.fits import CalibrationError, FitsFrame
from .detect import find_pair
from .options import Anchor, CometOptions


@dataclass(frozen=True, slots=True)
class Measurement:
    digest: str
    band: str
    instant: datetime
    clock: str
    registered: Path
    matrix: tuple[tuple[float, ...], ...]


def project(matrix, point: Anchor) -> np.ndarray:
    q = np.asarray(matrix, dtype=np.float64) @ (point.x, point.y, 1.0)
    if not np.isfinite(q).all() or abs(q[2]) < 1e-10:
        raise CalibrationError("COMET_TRANSFORM_INVALID", "Anchor does not project to a finite pixel")
    return q[:2] / q[2]


def _box(seed: np.ndarray, radius: int) -> tuple[int, int, int]:
    x, y = map(round, seed)
    return x, y, max(radius + 10, 48)


def _cutout(path: Path, x: int, y: int, r: int) -> np.ndarray:
    with FitsFrame(path) as img:
        h, w = img.shape
        if x < r or y < r or x + r >= w or y + r >= h:
            raise CalibrationError(
                "COMET_OFF_FRAME", "Predicted nucleus too close to the edge", path=str(path)
            )
        return img.read_rows(y - r, y + r + 1)[:, x - r : x + r + 1].astype(np.float64)


def _star_template(paths: list[Path], seed: np.ndarray, radius: int) -> np.ndarray | None:
    """Median of other same-filter frames at this place: the stars, without the moving nucleus."""
    x, y, r = _box(seed, radius)
    cuts = []
    for path in paths:
        try:
            cut = _cutout(path, x, y, r)
        except CalibrationError:
            continue
        if np.isfinite(cut).all():
            cuts.append(cut - np.median(cut))
    return np.median(np.stack(cuts), axis=0) if len(cuts) >= 3 else None


def centroid(
    path: Path, seed: np.ndarray, radius: int, stars: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Refine a prediction locally. Never use a failed prediction as a measurement."""
    x, y, r = _box(seed, radius)
    data = _cutout(path, x, y, r)
    if stars is not None:
        data = data - stars
    if not np.isfinite(data).all():
        raise CalibrationError("COMET_OFF_FRAME", "Incomplete coverage around the nucleus", path=str(path))
    # A 5x5 local sum excludes single-pixel noise. Estimate noise from
    # neighbouring differences rather than the bright, extended coma.
    filt = np.lib.stride_tricks.sliding_window_view(data, (5, 5)).mean(axis=(-1, -2))
    yy, xx = np.indices(filt.shape)
    dist = np.hypot(xx - (r - 2), yy - (r - 2))
    y1, x1 = np.unravel_index(np.argmax(np.where(dist <= radius, filt, -np.inf)), filt.shape)
    if dist[y1, x1] >= radius - 0.5:
        raise CalibrationError(
            "COMET_LOCK_LOST", "Peak touches the search boundary; check anchors", path=str(path)
        )
    centre = filt[y1, x1]
    background = np.median(data)
    noise = 1.4826 * np.median(np.abs(np.diff(data, axis=1))) / np.sqrt(2.0)
    snr = (centre - background) / max(noise, np.finfo(float).eps)
    if snr < 6:
        raise CalibrationError(
            "COMET_FAINT", "No significant central condensation in predicted window", path=str(path)
        )
    iy, ix = y1 + 2, x1 + 2
    window = data[iy - 7 : iy + 8, ix - 7 : ix + 8]
    if np.count_nonzero(window == window.max()) >= 6:
        raise CalibrationError(
            "COMET_PEAK_INVALID", "Unresolved hot pixel or flat-topped peak", path=str(path)
        )
    # Gaussian-weighted centroid whose width follows the measured core:
    # the half-maximum radius of the azimuthal profile above the local sky.
    gy, gx = np.indices(data.shape, dtype=np.float64)
    rr = np.hypot(gx - ix, gy - iy)
    sky = np.median(data[(rr > 0.75 * r) & (rr <= r)])
    lift = centre - sky
    profile = np.bincount(rr.astype(int).ravel(), (data - sky).ravel()) / np.maximum(
        np.bincount(rr.astype(int).ravel()), 1
    )
    below = np.nonzero(profile[1:] <= 0.5 * lift)[0]
    half = float(below[0] + 1) if below.size else 0.4 * r
    width = float(np.clip(half / 1.1774, 1.5, r / 4))
    cx, cy = float(ix), float(iy)
    for _ in range(50):
        d2 = (gx - cx) ** 2 + (gy - cy) ** 2
        wts = np.maximum(data - sky, 0.0) * np.exp(-d2 / (2 * width * width)) * (d2 < (3 * width) ** 2)
        total = wts.sum()
        if not total > 0:
            raise CalibrationError("COMET_PEAK_INVALID", "No signal at the nucleus", path=str(path))
        nx, ny = float((wts * gx).sum() / total), float((wts * gy).sum() / total)
        moved = np.hypot(nx - cx, ny - cy)
        cx, cy = nx, ny
        if moved < 1e-4:
            break
    if np.hypot(cx - (r + 0.0), cy - (r + 0.0)) > radius + 2:
        raise CalibrationError("COMET_LOCK_LOST", "Centroid left the search window", path=str(path))
    return np.array([x - r + cx, y - r + cy]), float(snr)


def fit_positions(times: np.ndarray, coords: np.ndarray, bands: list[str]) -> tuple[np.ndarray, dict]:
    """Fit in centered minutes with iterative outlier rejection.

    The frame with the largest held-out residual leaves the fit while that
    residual exceeds max(3 x robust RMS, 1.5 px) and each filter keeps three
    frames; it still receives its predicted position. Rows with NaN coordinates (no
    measurement) are never fitted. Curvature is added only when held-out
    errors improve.
    """
    ref = "G" if "G" in bands else sorted(set(bands))[0]
    others = sorted(set(bands) - {ref})
    bands_arr = np.array(bands)
    measured = np.isfinite(coords).all(axis=1)
    # A constant per-band term is identifiable only with enough time leverage.
    parts = [np.ones_like(times), times]
    for key in others:
        parts.append((bands_arr == key).astype(float))

    def solve(x, use):
        xu = x[use]
        if use.sum() <= x.shape[1] or np.linalg.matrix_rank(xu) < x.shape[1]:
            return None
        inv = np.linalg.pinv(xu)
        leverage = np.sum(xu * inv.T, axis=1)
        if np.max(leverage) > 0.995:
            return None
        beta = inv @ coords[use]
        loo = np.full(len(times), np.nan)
        loo[use] = np.linalg.norm((coords[use] - xu @ beta) / (1 - leverage[:, None]), axis=1)
        return x @ beta, beta, float(np.sqrt(np.nanmean(loo**2))), loo

    def fit(cols, use, reject):
        x = np.column_stack(cols)
        model = solve(x, use)
        # Remove one frame at a time, the worst held-out one, so that two
        # bad frames cannot hide each other by pulling the fit.
        while reject and model is not None:
            residual = np.linalg.norm(model[0][use] - coords[use], axis=1)
            limit = max(3 * float(np.sqrt(np.median(residual**2) / np.log(2))), 1.5)
            worst = int(np.nanargmax(model[3]))
            if model[3][worst] <= limit:
                break
            keep = use.copy()
            keep[worst] = False
            if np.count_nonzero(keep & (bands_arr == bands_arr[worst])) < 3:
                break
            nxt = solve(x, keep)
            if nxt is None:
                break
            use, model = keep, nxt
        return None if model is None else (*model[:3], use)

    model = fit(parts, measured, True)
    if model is None:
        raise CalibrationError(
            "COMET_TIME_DEGENERATE", "Insufficient within-filter motion or duplicate times"
        )
    # Curvature is judged on the frames the linear fit kept: a quadratic
    # extrapolates badly enough at the ends to reject good end frames.
    used = model[3]
    quadratic = fit([*parts, times**2], used, False) if np.count_nonzero(used) >= 8 else None
    curve = quadratic is not None and quadratic[2] < 0.9 * model[2]
    if curve:
        model = quadratic
    predicted, beta, cv, use = model
    residual = np.linalg.norm(predicted - coords, axis=1)
    if np.max(residual[use]) > 3.0 or cv > 2.0 or not np.isfinite(cv):
        raise CalibrationError(
            "COMET_TRACK_UNCERTAIN",
            f"Track residual {np.max(residual[use]):.2f} px, held-out RMS {cv:.2f} px; check anchor positions or split the session",
        )
    if np.linalg.norm(beta[1]) * np.ptp(times) < 2.0:
        raise CalibrationError("COMET_STATIONARY", "No measurable motion relative to the stars")
    return predicted, dict(
        model="quadratic" if curve else "linear",
        referenceBand=ref,
        referencePosition=beta[0].tolist(),
        pixelsPerMinute=beta[1].tolist(),
        curvature=beta[-1].tolist() if curve else [0.0, 0.0],
        filterOffsets={ref: [0.0, 0.0], **{b: beta[k + 2].tolist() for k, b in enumerate(others)}},
        leaveOneOutRmsPixels=cv,
        maxResidualPixels=float(residual[use].max()),
        rejectedFromFit=[int(i) for i in np.nonzero(~use)[0]],
    )


def track(rows: list[Measurement], options: CometOptions) -> dict:
    by_id = {r.digest: i for i, r in enumerate(rows)}
    if len(by_id) != len(rows):
        raise CalibrationError("COMET_DUPLICATE", "Identical input exposures")
    epoch = rows[0].instant + (rows[-1].instant - rows[0].instant) / 2
    times = np.array([(r.instant - epoch).total_seconds() / 60 for r in rows])
    if options.anchors:
        if len(options.anchors) != 2 or any(p.source_sha256 not in by_id for p in options.anchors):
            raise CalibrationError(
                "COMET_ANCHOR_EXCLUDED",
                "A selected anchor was excluded. Pick two retained frames for this session.",
            )
        marks = [
            (by_id[a.source_sha256], project(rows[by_id[a.source_sha256]].matrix, a)) for a in options.anchors
        ]
    else:
        ia, pa, ib, pb = find_pair([r.registered for r in rows], times)
        marks = [(ia, pa), (ib, pb)]
    seeds = []
    for i, point in marks:
        measured, _ = centroid(rows[i].registered, point, 24)
        seeds.append((times[i], measured, i))
    (ta, a, ia), (tb, b, ib) = sorted(seeds, key=lambda v: v[0])
    if tb <= ta or tb - ta < 0.4 * np.ptp(times):
        raise CalibrationError(
            "COMET_BASELINE_SHORT", "Choose marks spanning at least 40% of the usable time interval"
        )
    points = np.full((len(rows), 2), np.nan)
    snrs: list[float | None] = [None] * len(rows)
    failures: dict[int, str] = {}
    for k, (r, t) in enumerate(zip(rows, times, strict=True)):
        guess = a + (b - a) * (t - ta) / (tb - ta)
        # Same-filter frames whose nucleus is outside this measurement box.
        others = [
            o.registered
            for o, u in zip(rows, times, strict=True)
            if o.band == r.band and np.linalg.norm((b - a) * (u - t) / (tb - ta)) > _box(guess, 14)[2]
        ]
        try:
            point, snr = centroid(r.registered, guess, 14, _star_template(others, guess, 14))
        except CalibrationError as error:
            # One unmeasurable frame (a star on the nucleus, a cloud) only
            # leaves the fit; it is still shifted along the fitted track.
            failures[k] = error.code
            continue
        points[k], snrs[k] = point, snr
    for band in sorted({r.band for r in rows}):
        if sum(1 for k, r in enumerate(rows) if r.band == band and k not in failures) < 3:
            raise CalibrationError(
                "COMET_TRACK_UNCERTAIN", f"Fewer than three measurable nucleus positions in {band}"
            )
    fitted, model = fit_positions(times, points, [r.band for r in rows])
    # An end frame without a measurement (NaN) has not been recovered either.
    if not (np.linalg.norm(points[ia] - a) <= 2 and np.linalg.norm(points[ib] - b) <= 2):
        raise CalibrationError("COMET_LOCK_LOST", "Predicted motion did not recover both anchor points")
    rejected = set(model.pop("rejectedFromFit"))
    origin = np.asarray(model["referencePosition"])
    model["anchorSource"] = "manual" if options.anchors else "automatic"
    model["referenceUtc"] = epoch.isoformat()
    model["rejectedFromFit"] = [rows[k].digest for k in sorted(rejected)]
    model["frames"] = [
        dict(
            sourceSha256=row.digest,
            filter=row.band,
            midpointUtc=row.instant.isoformat(),
            timeSource=row.clock,
            measuredXY=point.tolist() if np.isfinite(point).all() else None,
            predictedXY=pos.tolist(),
            shiftXY=(origin - pos).tolist(),
            snr=snr,
            residualPixels=float(np.linalg.norm(pos - point)) if np.isfinite(point).all() else None,
            rejectedFromFit=k in rejected,
            **({"measurementError": failures[k]} if k in failures else {}),
        )
        for k, (row, point, pos, snr) in enumerate(zip(rows, points, fitted, snrs, strict=True))
    ]
    return model
