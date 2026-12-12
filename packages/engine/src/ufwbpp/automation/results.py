"""Read a project receipt without touching pixels unless verification is requested."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
from typing import Any

from ..errors import RuntimeConfigurationError
from ..integrity import canonical_json_document, sha256_digest


def _invalid(message: str) -> RuntimeConfigurationError:
    return RuntimeConfigurationError("PROJECT_RESULT_INVALID", message)


def _inside(root: Path, name: str) -> Path:
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise _invalid("artifact outside project or missing")
    return path


def _read(directory: Path) -> tuple[Path, dict[str, Any]]:
    root = directory.expanduser().resolve(strict=True)
    data = json.loads(_inside(root, "receipt.json").read_bytes())
    if not isinstance(data, dict) or "layout" not in data or "execution" not in data:
        raise _invalid("expected a run-project receipt")
    identifier = data.pop("receiptId", None)
    if identifier != "sha256:" + hashlib.sha256(canonical_json_document(data)).hexdigest():
        raise _invalid("receipt digest mismatch")
    return root, data


def _verified_file(root: Path, artifact: dict[str, Any]) -> Path:
    try:
        path = _inside(root, artifact["relativePath"])
    except FileNotFoundError as error:
        raise _invalid(f"artifact missing: {artifact['relativePath']}") from error
    if path.stat().st_size != artifact["sizeBytes"] or sha256_digest(path) != artifact["sha256"]:
        raise _invalid(f"artifact changed: {path.name}")
    return path


def inspect_result(directory: Path, *, verify: bool = False, offset: int | None = None) -> dict[str, Any]:
    root, receipt = _read(directory)
    execution = receipt["execution"]
    screening = execution.get("screening") or {}
    result = {
        "schemaVersion": 1,
        "state": receipt["state"],
        "code": receipt["code"],
        "success": receipt["success"],
        "receiptPath": str(root / "receipt.json"),
        "screening": {k: v for k, v in screening.items() if k != "frames"},
        "channels": [row for run in execution.get("subruns", []) for row in run.get("admission", [])],
        "warnings": execution.get("sourceExtraction", {}).get("warnings", []),
        "mosaicIssues": {
            band: {key: verdict for key, verdict in item.get("gates", {}).items() if verdict != "PASS"}
            for band, item in execution.get("mosaics", {}).items()
            if item.get("verdict") in ("WARN", "FAIL")
        },
    }
    if offset is not None:
        frames = screening.get("frames", [])
        result["frames"] = frames[offset : offset + 20]
        result["frameCount"] = len(frames)
    if not receipt["success"]:
        return {**result, "message": receipt.get("message"), "artifactsVerified": False}

    final = receipt["finalProducts"]
    gate = final["resultGate"]
    if (
        receipt["state"] != "SOLVED"
        or gate["status"] != "PASS"
        or not all(
            gate.get(key) is True
            for key in (
                "allMonoProductsSolved",
                "managedCatalogEvidenceRequired",
                "sourceIdentityVerifiedAtCommit",
                "mosaicCoverageOverlapSeamPassed",
            )
        )
    ):
        raise _invalid("the project did not pass its final gate")
    artifacts = []
    unavailable = []
    for item in final["artifacts"]:
        if verify:
            _verified_file(root, item)
        else:
            try:
                path = _inside(root, item["relativePath"])
                if path.stat().st_size != item["sizeBytes"]:
                    unavailable.append(item["relativePath"])
            except FileNotFoundError:
                unavailable.append(item["relativePath"])
        row = {"kind": item["kind"], "path": item["relativePath"]}
        if "filter" in item:
            row["filter"] = item["filter"]
        if item["kind"] in ("SOLVED_MONO_FITS", "LINEAR_RGB_FITS"):
            sky = item["astrometry"]
            if item["finalGate"]["status"] != "PASS" or sky["state"] != "SOLVED" or not sky["catalogManaged"]:
                raise _invalid("missing solved catalog evidence")
            row["astrometry"] = {
                k: sky[k] for k in ("state", "pixelScaleArcsec", "matchedStars", "rmsArcsec") if k in sky
            }
        artifacts.append(row)
    if not any(item["kind"] == "SOLVED_MONO_FITS" for item in artifacts):
        raise _invalid("no solved master")
    if unavailable:
        result.update(
            state="INCOMPLETE",
            success=False,
            code="ARTIFACT_UNAVAILABLE",
            recordedState=receipt["state"],
            unavailable=unavailable,
        )
    return {**result, "artifactsVerified": verify, "artifacts": artifacts, "rgbState": gate["rgbState"]}


def preview(directory: Path, relative_path: str) -> dict[str, str]:
    """Return one receipted image, never an arbitrary file or a linear master."""
    from PIL import Image

    root, data = _read(directory)
    for item in data.get("finalProducts", {}).get("artifacts", []):
        if item["relativePath"] == relative_path and item["kind"] in ("MONO_PREVIEW_PNG", "RGB_PREVIEW_PNG_16"):
            path = _verified_file(root, item)
            break
    else:
        frames = (data["execution"].get("screening") or {}).get("frames", [])
        if not any(f.get("reviewPreview") == relative_path for f in frames):
            raise _invalid("select a preview listed by inspect")
        path = _inside(root, relative_path)
    with Image.open(path, formats=["PNG", "JPEG"]) as image:
        if max(image.size) > 4096:
            raise _invalid("preview exceeds size limit")
        image.thumbnail((1280, 1280))
        stream = io.BytesIO()
        image.convert("RGB").save(stream, "JPEG", quality=86)
    return {"type": "image", "mimeType": "image/jpeg", "data": base64.b64encode(stream.getvalue()).decode()}
