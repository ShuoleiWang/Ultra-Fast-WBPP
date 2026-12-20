"""Grouping, assembly and derivative publication for moving targets."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path, PurePosixPath
import shutil

from ..comet.sessions import retained_anchor_hint, sessions
from ..image_io.fits import CalibrationError
from ..integrity import sha256_digest
from ..stacking.comet import integrate_comet
from .common import _emit
from .contracts import E2EError, IntegrationMode, ProgressStage


def group_sessions(request, sources):
    base = request.e2e_request
    options = base.comet
    if (
        base.integration_mode != IntegrationMode.ORDINARY
        or base.pipeline_parameters.proper_coaddition.enabled
        or base.explicit_selection
        or request.review_selections
        or base.review_approvals
    ):
        raise E2EError(
            "COMET_OPTIONS_UNSUPPORTED",
            "Use Standard integration without manual review selections or drizzle",
        )
    groups = sessions(request.inventory, options.gap_minutes)
    digests = {s.path: s.sha256 for s in sources if s.role == "LIGHT"}
    if len(set(digests.values())) != len(digests):
        raise E2EError("COMET_DUPLICATE", "Identical exposures cannot be used as distinct comet frames")
    if not options.anchors:
        # Automatic: each session finds its own comet after registration.
        return [({row.path for row in group}, options) for group in groups]
    groups_with_anchors = []
    anchors = {a.source_sha256: a for a in options.anchors}
    if len(options.anchors) != 2 * len(groups):
        raise E2EError("COMET_ANCHOR_COUNT", "Select two anchors for every comet session")
    for group in groups:
        paths = {row.path for row in group}
        points = []
        for row in group:
            point = anchors.get(digests[row.path])
            if point is None:
                continue
            if point.x >= row.width or point.y >= row.height:
                raise E2EError("COMET_ANCHOR_BOUNDS", "Anchor outside the original Light")
            points.append(point)
        if len(points) != 2:
            raise E2EError("COMET_ANCHOR_STALE", "Select two current Light frames in each session")
        groups_with_anchors.append((paths, replace(options, anchors=tuple(points))))
    return groups_with_anchors


def check_retained_anchors(request, screening, identities) -> None:
    """Stage after screening: a screened-out anchor has no stellar transform.

    Stop before calibration and give a pair of retained UTC times for the picker.
    """
    hint = retained_anchor_hint(request.comet, screening.passed, identities)
    if hint:
        raise E2EError("COMET_ANCHOR_EXCLUDED", hint)


def integrate_moving_frame(request, pipeline_result, receipt, identities, destination, work, progress) -> dict:
    """Stage after the stellar solve: fit the comet track and stack in its frame."""
    _emit(progress, ProgressStage.INTEGRATION, "running", "fitting comet motion and integrating the moving frame")
    try:
        return integrate_comet(
            pipeline_result,
            receipt,
            request.comet,
            {item.path: item.sha256 for item in identities},
            request.pipeline_parameters,
            destination,
            work,
        )
    except CalibrationError as error:
        raise E2EError(error.code, str(error), path=error.path) from error


def collect_session(folder, records, gates, screenings, artifacts):
    name = folder.name
    path = folder / "receipt.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    final = receipt["finalProducts"]
    gates.append(final["resultGate"])
    screening = receipt["execution"]["screening"]
    for frame in screening["frames"]:
        frame["target"] = name
        if frame.get("reviewPreview"):
            frame["reviewPreview"] = f"{name}/{frame['reviewPreview']}"
    screenings.append({"screening": screening})
    records["subruns"].append(
        dict(receipt=f"{name}/receipt.json", receiptSha256=sha256_digest(path), name=name, success=True)
    )
    for record in final["guiArtifacts"]:
        relative = record.get("relativePath", record["path"])
        original = folder / relative
        if not original.resolve().is_relative_to(folder) or sha256_digest(original) != record["sha256"]:
            raise E2EError("COMET_ARTIFACT_INVALID", "Session output changed before publication")
        rel = f"{name}/{relative}"
        artifacts.append(dict(record, path=rel, relativePath=rel, target=name))


def publish_derivatives(staging, records, artifacts, products, previews, artifact):

    if len(records["subruns"]) != 1:
        raise E2EError("COMET_SESSION_INVALID", "A comet session must have one stellar field")
    root = (staging / records["subruns"][0]["receipt"]).parent / "products" / "Comet"
    manifest = root / "track.json"
    if not manifest.is_file():
        raise E2EError("COMET_INCOMPLETE", "Missing comet tracking evidence")
    info = json.loads(manifest.read_text(encoding="utf-8"))
    if not info["products"] or info["astrometry"] != "UNSOLVED":
        raise E2EError("COMET_INCOMPLETE", "Invalid comet tracking evidence")
    final = staging / "Comet"
    final.mkdir()
    bands = {p["path"]: p["filter"] for p in info["products"]}
    expected = {"track.json"}
    for relative in bands:
        for suffix in (".fits", ".png", ".coverage.fits", ".accepted.fits", ".rejected.fits"):
            expected.add(Path(relative).with_suffix(suffix).as_posix())
    extra = info.get("additionalFiles", [])
    if not isinstance(extra, list) or not all(
        isinstance(name, str)
        and name
        and not PurePosixPath(name).is_absolute()
        and ".." not in PurePosixPath(name).parts
        and PurePosixPath(name).as_posix() == name
        for name in extra
    ):
        raise E2EError("COMET_INCOMPLETE", "Invalid list of additional comet files")
    expected |= set(extra)
    if expected != {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}:
        raise E2EError("COMET_INCOMPLETE", "Missing or unexpected file in comet products")
    picture = root / "Picture.png"
    if picture.is_file():
        # The picture leads the comet variant's previews.
        ordered = [picture, *(p for p in sorted(root.rglob("*")) if p != picture)]
    else:
        ordered = sorted(root.rglob("*"))
    for source in ordered:
        if source.is_symlink():
            raise E2EError("COMET_ARTIFACT_INVALID", "Comet artifacts must be local regular files")
        if not source.is_file():
            continue
        target = final / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError:
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
                dst.flush()
                os.fsync(dst.fileno())
        relative = source.relative_to(root)
        top = relative.parts[0]
        if relative.as_posix() == "Picture.png":
            kind = "COMET_PICTURE_PNG"
            previews.append(target)
        elif relative.parent == Path(".") and relative.stem == "Picture16":
            kind = "COMET_PICTURE_16BIT"
        elif len(relative.parts) > 1 and top == "CometOnly" and source.suffix == ".fits":
            kind = "COMET_ONLY_FITS"
        elif len(relative.parts) > 1 and top == "StarsOnly" and source.suffix == ".fits":
            kind = "COMET_STARS_FITS"
        elif relative.as_posix() in extra:
            kind = "COMET_EVIDENCE"
        elif source.suffix == ".png":
            kind = "MONO_PREVIEW_PNG"
            previews.append(target)
        elif source.suffix == ".fits" and len(source.suffixes) == 1:
            kind = "COMET_ALIGNED_FITS"
            products.append(target)
        else:
            kind = "COMET_EVIDENCE"
        entry = artifact(target, staging, kind)
        entry.update(variant="comet", primaryProduct=False, coordinateFrame="COMET", wcsValidated=False)
        if kind in {"MONO_PREVIEW_PNG", "COMET_ALIGNED_FITS"}:
            entry["filter"] = bands[relative.with_suffix(".fits").as_posix()]
        artifacts.append(entry)
