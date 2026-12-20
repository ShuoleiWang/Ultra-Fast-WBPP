"""Session boundaries and anchor images, before any deep-sky panel clustering."""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from astropy.io import fits

from ..errors import RuntimeConfigurationError
from ..integrity import sha256_digest
from ..models import AssetRole, AssetStatus, ProjectInventory


@dataclass(frozen=True, slots=True)
class Exposure:
    path: str
    when: datetime
    clock: str
    night: str
    band: str
    width: int
    height: int
    target: str
    session: str


def midpoint(header) -> tuple[datetime, str]:
    if str(header.get("TIMESYS", "UTC")).strip().upper() != "UTC":
        raise ValueError("expected UTC for DATE-AVG or DATE-OBS")
    for key in ("DATE-AVG", "DATE-OBS"):
        if key not in header:
            continue
        stamp = str(header[key]).strip()
        if len(stamp) < 19:
            raise ValueError(f"{key} needs date and time including seconds")
        instant = datetime.fromisoformat(stamp)
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=timezone.utc)
        instant = instant.astimezone(timezone.utc)
        if key == "DATE-AVG":
            return instant, key
        exposure = float(header.get("EXPTIME", header.get("EXPOSURE", 0)))
        if not math.isfinite(exposure) or exposure <= 0:
            raise ValueError("positive EXPTIME required with DATE-OBS")
        return instant + timedelta(seconds=exposure / 2), "DATE-OBS+EXPTIME/2"
    raise ValueError("missing DATE-AVG and DATE-OBS")


def sessions(inventory: ProjectInventory, gap_minutes: int = 90) -> list[list[Exposure]]:
    if type(gap_minutes) is not int or not 1 <= gap_minutes <= 720:
        raise RuntimeConfigurationError("COMET_GAP_INVALID", "gapMinutes must be between 1 and 720")
    rows: list[Exposure] = []
    for a in inventory.assets:
        if a.role != AssetRole.LIGHT:
            continue
        keys = dict(a.grouping_keywords)
        if (
            a.status != AssetStatus.READY
            or a.channels != 1
            or a.cfa_pattern.upper() not in {"", "NONE", "UNKNOWN", "MONO", "UNSPECIFIED"}
            or not a.format.upper().startswith("FITS")
            or "PANEL" in keys
        ):
            raise RuntimeConfigurationError(
                "COMET_INPUT_UNSUPPORTED", "Comet mode requires mono FITS Lights without PANEL groups"
            )
        try:
            h = fits.getheader(a.path)
            stamp, origin = midpoint(h)
            local = str(h.get("DATE-LOC", "")).strip()
            night = (datetime.fromisoformat(local) - timedelta(hours=12)).date().isoformat() if local else ""
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            raise RuntimeConfigurationError("COMET_TIME_INVALID", f"{Path(a.path).name}: {exc}") from exc
        rows.append(
            Exposure(
                a.path,
                stamp,
                origin,
                night,
                a.filter_name,
                a.width,
                a.height,
                a.target.strip().casefold(),
                keys.get("SESSION", ""),
            )
        )
    if not rows:
        raise RuntimeConfigurationError("COMET_NO_LIGHTS", "No usable Lights")
    if len({r.target for r in rows}) != 1:
        raise RuntimeConfigurationError("COMET_MULTIPLE_TARGETS", "Select only one comet per project")
    groups: list[list[Exposure]] = []
    for r in sorted(rows, key=lambda row: (row.when, row.band, row.path)):
        prev = groups[-1][-1] if groups else None
        if (
            prev is None
            or r.when - prev.when > timedelta(minutes=gap_minutes)
            or r.session != prev.session
            or (r.night and prev.night and r.night != prev.night)
        ):
            groups.append([])
        groups[-1].append(r)
    for group in groups:
        if len(group) < 3 or group[0].when == group[-1].when:
            raise RuntimeConfigurationError(
                "COMET_SESSION_TOO_SHORT", "Each session needs at least three Lights and a time baseline"
            )
    return groups


def preview(row: Exposure) -> str:
    from ..blink.imaging import encode_image
    from PIL import Image

    with fits.open(row.path, memmap=False) as hdul:
        values = np.asarray(hdul[0].data, dtype=np.float32)
    if values.shape != (row.height, row.width):
        raise RuntimeConfigurationError("COMET_GEOMETRY_INVALID", "Unexpected primary HDU geometry")
    scale = min(1.0, 1152 / max(values.shape))
    image = Image.fromarray(values).resize(
        (round(row.width * scale), round(row.height * scale)), Image.Resampling.BOX
    )
    a = np.asarray(image, dtype=np.float32)
    sky = float(np.nanmedian(a))
    sigma = max(float(np.nanmedian(np.abs(a - sky))) * 1.4826, 1e-9)
    if not np.isfinite(sky + sigma):
        raise RuntimeConfigurationError("COMET_PREVIEW_INVALID", "No finite sky samples")
    view = np.arcsinh(np.maximum((a - sky) / sigma, -1.0) / 3.0)
    pixels = np.clip(32 + np.nan_to_num(view) * 39, 0, 255).astype(np.uint8)
    encoded = encode_image(pixels, format_name="jpeg", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def plan_sessions(
    inventory: ProjectInventory, gap_minutes: int = 90, *, images: bool = False, indices=None
) -> dict:
    groups = sessions(inventory, gap_minutes)
    if indices is not None and (not isinstance(indices, list) or len(indices) != len(groups)):
        raise RuntimeConfigurationError(
            "COMET_INDEX_INVALID", "Specify one pair of frame indices per session"
        )
    result = []
    for i, group in enumerate(groups):
        pair = [0, len(group) - 1] if indices is None else indices[i]
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(v) is not int for v in pair)
            or not 0 <= pair[0] < pair[1] < len(group)
        ):
            raise RuntimeConfigurationError(
                "COMET_INDEX_INVALID", "Select two different frames in time order"
            )
        if group[pair[0]].when == group[pair[1]].when:
            raise RuntimeConfigurationError("COMET_INDEX_INVALID", "Select two different exposure times")
        frames = []
        for j, row in enumerate(group):
            record = dict(
                name=Path(row.path).name,
                midpointUtc=row.when.isoformat(),
                timeSource=row.clock,
                filter=row.band,
                width=row.width,
                height=row.height,
            )
            if j in pair:
                record["sourceSha256"] = sha256_digest(row.path)
                if images:
                    record["preview"] = preview(row)
            frames.append(record)
        result.append(dict(frames=frames, indices=pair))
    return dict(schemaVersion=1, kind="comet-plan-v1", gapMinutes=gap_minutes, sessions=result)


def retained_anchor_hint(options, passed, identities) -> str | None:
    digests = {item.path: item.sha256 for item in identities}
    available = {digests[str(path)] for path in passed}
    if all(a.source_sha256 in available for a in options.anchors):
        return None
    times = sorted(midpoint(fits.getheader(path))[0] for path in passed)
    return (
        f"An anchor was screened out. Try the retained frames at "
        f"{times[0]:%Y-%m-%d %H:%M:%S} and {times[-1]:%Y-%m-%d %H:%M:%S} UTC."
    )
