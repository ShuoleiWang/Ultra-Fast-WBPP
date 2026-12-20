"""Secondary linear stacks in a moving frame, never a stellar WCS solution."""

from __future__ import annotations

import math
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from astropy.io import fits

from ..comet import separation as sep
from ..comet.options import CometOptions
from ..comet.sessions import midpoint
from ..comet.track import Measurement, track
from ..image_io.fits import atomic_publish_file
from ..integrity import canonical_json_document
from ..platform import remove_file
from ..products.comet_picture import render_comet_picture
from ..products.preview import render_auto_stretch_preview
from .crop import _crop_fits
from .integration import (
    CalibrationError,
    FitsFloatWriter,
    _expression_rows,
    _open_expression_sources,
    FrameExpression,
    IntegrationMapPaths,
    integrate_expressions,
    read_frame_info,
)
from .parameters import OUTPUT_STATE, PipelineParameters, PipelineResult, PixelTransform
from .warp import _register_frame

ALGORITHM = "comet-stellar-track-v1"


def compose_shift(matrix, dx: float, dy: float) -> PixelTransform:
    """Left composition: the fitted shift is in the stellar output grid."""
    translation = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])
    return PixelTransform.from_value(translation @ np.asarray(matrix, dtype=np.float64))


def shift_grid(values, xs, ys, dx, dy, shape):
    """Translate a bilinear grid, resampling only the new boundary nodes."""
    if not values:
        return (), (), ()
    h, w = shape
    x, y = np.asarray(xs) + dx, np.asarray(ys) + dy
    tx = np.unique(np.clip(x, 0, w - 1))
    ty = np.unique(np.clip(y, 0, h - 1))
    if len(tx) < 2:
        tx = np.array([0, w - 1])
    if len(ty) < 2:
        ty = np.array([0, h - 1])
    a = np.asarray([np.interp(tx, x, row) for row in values])
    b = np.asarray([np.interp(ty, y, col) for col in a.T]).T
    return tuple(map(tuple, b.tolist())), tuple(tx.tolist()), tuple(ty.tolist())


def _expression(path: Path, frame, dx: float, dy: float, shape) -> FrameExpression:
    # Output u samples the old normalized image at u-shift. A grid node
    # therefore moves by +shift; moving just the signal would misplace gradients.
    offset, xo, yo = shift_grid(frame.offset_grid, frame.offset_grid_x, frame.offset_grid_y, dx, dy, shape)
    weight, xw, yw = shift_grid(frame.weight_grid, frame.weight_grid_x, frame.weight_grid_y, dx, dy, shape)
    return FrameExpression(
        str(path),
        scale=frame.normalization_scale,
        offset=frame.normalization_offset,
        offset_grid=offset,
        offset_grid_x=xo,
        offset_grid_y=yo,
        weight_grid=weight,
        weight_grid_x=xw,
        weight_grid_y=yw,
    )


def _slices(rows, count: int):
    if count == 1:
        return []
    # Find the latest feasible start for each suffix. Count alone does not
    # guarantee another complete window when filters are acquired in blocks.
    bands = {r.band for r in rows}
    latest = [len(rows)]
    for _ in range(count - 1):
        remaining = dict.fromkeys(bands, 2)
        for j in range(latest[-1] - 1, 0, -1):
            band = rows[j].band
            if band in remaining:
                remaining[band] -= 1
                if not remaining[band]:
                    del remaining[band]
            if not remaining and rows[j - 1].instant < rows[j].instant:
                latest.append(j)
                break
        else:
            raise CalibrationError(
                "COMET_SLICE_COVERAGE", "Each time slice needs two retained exposures per filter"
            )
    # Stay close to equal elapsed time while keeping all bands on one clock.
    start, duration = rows[0].instant, rows[-1].instant - rows[0].instant
    boundaries = [0]
    for i in range(1, count):
        counts = dict.fromkeys(bands, 0)
        target = start + duration * (i / count)
        candidates = []
        for j in range(boundaries[-1] + 1, latest[count - i] + 1):
            counts[rows[j - 1].band] += 1
            left, right = rows[j - 1].instant, rows[j].instant
            if left < right and min(counts.values()) >= 2:
                candidates.append((abs(left + (right - left) / 2 - target), j))
        if not candidates:
            raise CalibrationError(
                "COMET_SLICE_COVERAGE",
                "Reduce the number of time slices. Each needs two retained exposures per filter",
            )
        boundaries.append(min(candidates)[1])
    boundaries.append(len(rows))
    return [rows[i:j] for i, j in zip(boundaries, boundaries[1:])]


def integrate_comet(
    pipeline: PipelineResult,
    receipt: dict,
    options: CometOptions,
    source_digests: dict[str, str],
    parameters: PipelineParameters,
    destination: Path,
    work: Path,
) -> dict:
    """Use the last admission pass. No accepted-mask bit from the stellar stack is read."""
    groups = pipeline.drizzle_groups
    if not groups or set(groups) != set(receipt["statistics"]["integrationGroups"]):
        raise CalibrationError("COMET_GROUPS_INCOMPLETE", "Missing calibrated group for comet integration")
    rows = []
    frames = {}
    registration = receipt["registration"]
    for band, group in sorted(groups.items()):
        if group.output_grid is not None or group.channel is not None or len(group.frames) < 2:
            raise CalibrationError(
                "COMET_GROUP_UNSUPPORTED", "Comet mode needs mono filters with two or more retained exposures"
            )
        for frame in group.frames:
            source = frame.source_path
            instant, clock = midpoint(fits.getheader(source))
            digest = source_digests[source]
            registered = Path(pipeline.output_directory) / registration[source]["outputs"][band]["path"]
            rows.append(Measurement(digest, band, instant, clock, registered, frame.input_to_reference))
            frames[digest] = frame
    rows.sort(key=lambda x: (x.instant, x.band, x.digest))
    fit = track(rows, options)
    windows = [rows, *_slices(rows, options.slices)]
    shifts = {row["sourceSha256"]: row["shiftXY"] for row in fit["frames"]}
    offsets = np.array(list(shifts.values()))
    crops = [g["crop"] for g in receipt["statistics"]["integrationGroups"].values()]
    # Intersect the shifted ordinary footprints, with an interpolation guard.
    top = max(q[0] for q in crops) + math.ceil(max(0, offsets[:, 1].max())) + 3
    left = max(q[1] for q in crops) + math.ceil(max(0, offsets[:, 0].max())) + 3
    bottom = min(q[2] for q in crops) + math.floor(min(0, offsets[:, 1].min())) - 3
    right = min(q[3] for q in crops) + math.floor(min(0, offsets[:, 0].min())) - 3
    x, y = fit["referencePosition"]
    if not (left + 8 < x < right - 8 and top + 8 < y < bottom - 8):
        raise CalibrationError("COMET_NO_COMMON_GRID", "No common footprint around the nucleus")
    crop = (top, left, bottom, right)
    destination.mkdir()
    work.mkdir()
    expressions = {}
    for i, row in enumerate(rows):
        frame = frames[row.digest]
        dx, dy = shifts[row.digest]
        target = work / f"{i}.fits"
        info = read_frame_info(frame.source_path)
        calibrated = read_frame_info(frame.calibrated_path)
        if (
            info.normalized_unit_scale is None
            or info.normalized_unit_scale != calibrated.normalized_unit_scale
        ):
            raise CalibrationError(
                "COMET_DOMAIN_INVALID", "Expected one resolved FITS numeric domain across each filter"
            )
        execution = {}
        _register_frame(
            Path(frame.calibrated_path),
            target,
            compose_shift(row.matrix, dx, dy),
            info,
            max_memory_bytes=parameters.registration_memory_bytes,
            resampler=parameters.registration_resampler,
            source_exposure_seconds=frame.exposure_seconds,
            execution=execution,
            durable=False,
        )
        expressions[row.digest] = _expression(target, frame, dx, dy, info.shape)
        fit["frames"][i]["resampler"] = execution.get("warpKernel")
    products = []
    for i, subset in enumerate(windows):
        output = destination if i == 0 else destination / f"T{i:02d}"
        if i:
            output.mkdir()
        for j, band in enumerate(sorted(groups)):
            selected = [r for r in subset if r.band == band]
            token = f"{i}-{j}"
            name = band if band.isascii() and band.isalnum() and len(band) <= 20 else f"filter-{j + 1}"
            group = groups[band]
            header = {
                **group.metadata,
                "IMAGETYP": "Comet aligned",
                "OAFSTATE": OUTPUT_STATE,
                "OAFWCS": "UNSOLVED",
                "OAFCOMET": ALGORITHM,
                "OAFINTTM": sum(frames[r.digest].exposure_seconds for r in selected),
                "CMTX0": float(x - left + 1),
                "CMTY0": float(y - top + 1),
                "CMTUTC": fit["referenceUtc"],
                "CROPX0": left,
                "CROPY0": top,
            }
            full = work / f"{token}-stack.fits"
            maps = IntegrationMapPaths(
                *(work / f"{token}-{kind}.fits" for kind in ("count", "coverage", "rejected"))
            )
            result = integrate_expressions(
                [expressions[r.digest] for r in selected],
                full,
                metadata=header,
                parameters=parameters.integration,
                quality_weights=[
                    registration[frames[r.digest].source_path]["qualityWeight"] for r in selected
                ],
                map_paths=maps,
                durable=False,
            )
            product = output / f"{name}.fits"
            stats, _ = _crop_fits(
                full, product, crop, header, max_memory_bytes=parameters.registration_memory_bytes
            )
            if stats.invalid_pixels:
                raise CalibrationError(
                    "COMET_NO_COVERAGE", "Some pixels have no valid samples inside the comet footprint"
                )
            for suffix, path in (
                ("coverage", maps.coverage),
                ("accepted", maps.accepted_count),
                ("rejected", maps.rejection_count),
            ):
                _crop_fits(
                    Path(path),
                    output / f"{name}.{suffix}.fits",
                    crop,
                    {**header, "IMAGETYP": suffix},
                    max_memory_bytes=parameters.registration_memory_bytes,
                )
            preview = render_auto_stretch_preview(
                product,
                output / f"{name}.png",
                max_long_edge=parameters.preview_max_long_edge,
                preserve_peak=True,
                max_memory_bytes=parameters.registration_memory_bytes,
            )
            products.append(
                dict(
                    path=product.relative_to(destination).as_posix(),
                    filter=band,
                    window=i,
                    startUtc=selected[0].instant.isoformat(),
                    endUtc=selected[-1].instant.isoformat(),
                    sources=[r.digest for r in selected],
                    weights=list(result.weights),
                    acceptedSamples=result.accepted_samples,
                    rejectedSamples=result.rejected_samples,
                    preview={
                        "stretch": "asinh-noise-peak-v1",
                        "black": preview.black_point,
                        "white": preview.white_point,
                        "mad": preview.mad,
                        "flipVertical": preview.flipped_vertically,
                    },
                    integration={
                        "backend": result.execution["selectedBackend"],
                        "method": result.execution["rejectionMask"]["method"],
                        "rejectionKernel": result.execution["rejectionMask"]["kernel"],
                        "reducer": result.execution["reducer"],
                    },
                )
            )
    record = dict(
        algorithm=ALGORITHM,
        options=options.serializable(),
        coordinateSystem="stellar-reference-xy-zero-based",
        cropTopLeftBottomRight=list(crop),
        astrometry="UNSOLVED",
        stellarMaskReused=False,
        integrationParameters=parameters.integration.serializable(),
        track=fit,
        products=products,
    )
    record["additionalFiles"] = _separate(rows, frames, groups, expressions, products, fit, crop, destination)
    with (destination / "track.json").open("xb") as stream:
        stream.write(canonical_json_document(record))
    return record


def _evaluate(expression: FrameExpression) -> np.ndarray:
    """The normalised frame exactly as ``integrate_expressions`` reads it."""
    with ExitStack() as stack:
        sources = _open_expression_sources(stack, [expression])
        height = next(iter(sources.values())).shape[0]
        return _expression_rows(expression, sources, 0, height, division_floor=0.0).astype(np.float32)


def _write_fits(path: Path, values: np.ndarray, header: dict) -> None:
    temporary = path.with_name(f".{path.name}.partial")
    try:
        with FitsFloatWriter(temporary, values.shape, header) as writer:
            writer.write_rows(0, np.ascontiguousarray(values, dtype=np.float32))
        atomic_publish_file(temporary, path, what="master")
    finally:
        remove_file(temporary)


def _separate(rows, frames, groups, expressions, products, fit, crop, destination):
    """Comet-only and stars-only layers of the full window; fail closed on any gate."""
    started = time.perf_counter()
    top, left, bottom, right = crop
    x, y = fit["referencePosition"]
    full = {p["filter"]: p for p in products if p["window"] == 0}
    names = {}
    bands = {}
    for j, band in enumerate(sorted(groups)):
        selected = [r for r in rows if r.band == band]
        stars, comets, shifts = [], [], []
        for r in selected:
            frame = frames[r.digest]
            shifts.append(next(f["shiftXY"] for f in fit["frames"] if f["sourceSha256"] == r.digest))
            comets.append(_evaluate(expressions[r.digest]))
            stars.append(_evaluate(_expression(Path(r.registered), frame, 0.0, 0.0, comets[-1].shape)))
        bands[band] = sep.BandFrames(
            np.stack(stars), np.stack(comets), np.asarray(shifts, float), np.asarray(full[band]["weights"], float)
        )
        names[band] = Path(full[band]["path"]).stem
    loaded = time.perf_counter() - started
    record: dict = dict(algorithm=sep.ALGORITHM, inputs="star- and comet-registered normalised frames")
    try:
        result = sep.separate(bands, (float(x), float(y)))
    except (ValueError, ZeroDivisionError, np.linalg.LinAlgError) as error:
        record.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        result = None
    del bands
    files: list[str] = []
    if result is not None:
        record.update(
            status=result.status,
            gates=result.gates,
            diagnostics=result.diagnostics,
            seconds=dict(load=loaded, **result.seconds),
        )
    if result is not None and result.status == "PASS":
        for kind, layers, imagetyp in (
            ("CometOnly", result.comet, "Comet only"),
            ("StarsOnly", result.stars, "Stars only"),
        ):
            folder = destination / kind
            folder.mkdir()
            for band, values in sorted(layers.items()):
                header = {
                    **groups[band].metadata,
                    "IMAGETYP": imagetyp,
                    "OAFSTATE": OUTPUT_STATE,
                    "OAFWCS": "UNSOLVED",
                    "OAFCOMET": ALGORITHM,
                    "OAFCSEP": sep.ALGORITHM,
                    "CMTX0": float(x - left + 1),
                    "CMTY0": float(y - top + 1),
                    "CMTUTC": fit["referenceUtc"],
                    "CROPX0": left,
                    "CROPY0": top,
                }
                path = folder / f"{names[band]}.fits"
                _write_fits(path, values[top:bottom, left:right], header)
                files.append(path.relative_to(destination).as_posix())
        record["picture"] = _picture(destination, names, files, (x - left, y - top), result, full)
    record["seconds"] = dict(record.get("seconds", {}), total=time.perf_counter() - started)
    with (destination / "separation.json").open("xb") as stream:
        stream.write(canonical_json_document(_json_safe(record)))
    return [*files, "separation.json"]


def _picture(destination, names, files, head_xy, result, full):
    comet = {b: destination / "CometOnly" / f"{n}.fits" for b, n in names.items()}
    stars = {b: destination / "StarsOnly" / f"{n}.fits" for b, n in names.items()}
    try:
        picture = render_comet_picture(
            comet,
            stars,
            destination / "Picture.png",
            destination / "Picture16.png",
            head_xy=(float(head_xy[0]), float(head_xy[1])),
            stellar_fwhm_pixels=float(result.diagnostics["stellarFwhmPixels"]),
            flip_vertical=bool(next(iter(full.values()))["preview"]["flipVertical"]),
        )
    except CalibrationError as error:
        return dict(status="FAIL", code=getattr(error, "code", None), message=str(error))
    files.extend(p for p in ("Picture.png", "Picture16.png") if (destination / p).exists())
    return picture


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value
