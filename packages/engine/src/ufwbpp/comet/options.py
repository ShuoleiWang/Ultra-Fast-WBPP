"""Wire contract for comet mode: automatic detection, or two native-pixel anchors per session."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class Anchor:
    source_sha256: str
    x: float
    y: float

    @classmethod
    def parse(cls, item: Any) -> Anchor:
        if not isinstance(item, Mapping) or set(item) != {"sourceSha256", "x", "y"}:
            raise ValueError("comet anchors need sourceSha256, x and y")
        digest = item["sourceSha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
            raise ValueError("invalid comet anchor SHA-256")
        for v in (item["x"], item["y"]):
            if type(v) not in (int, float) or not 0 <= v <= 1_000_000 or not math.isfinite(v):
                raise ValueError("comet anchor coordinates must be finite, non-negative pixels")
        return cls(digest, float(item["x"]), float(item["y"]))

    def serializable(self) -> dict[str, Any]:
        return {"sourceSha256": self.source_sha256, "x": self.x, "y": self.y}


@dataclass(frozen=True, slots=True)
class CometOptions:
    anchors: tuple[Anchor, ...] = ()
    gap_minutes: int = 90
    slices: int = 1

    @classmethod
    def parse(cls, obj: Any) -> CometOptions | None:
        if not isinstance(obj, Mapping) or set(obj) - {"enabled", "anchors", "gapMinutes", "slices"}:
            raise ValueError("invalid comet recipe fields")
        if obj.get("enabled") is False and len(obj) == 1:
            return None
        if obj.get("enabled") is not True:
            raise ValueError("comet.enabled must be true when configuring comet mode")
        gap, slices = obj.get("gapMinutes", 90), obj.get("slices", 1)
        if type(gap) is not int or not 1 <= gap <= 720 or type(slices) is not int or not 1 <= slices <= 8:
            raise ValueError("comet.gapMinutes must be 1..720 and slices must be 1..8")
        # No anchors: the comet is found automatically in every session.
        raw = obj.get("anchors", [])
        if not isinstance(raw, list) or len(raw) % 2:
            raise ValueError("provide two comet anchors for each session")
        points = tuple(Anchor.parse(item) for item in raw)
        if len({p.source_sha256 for p in points}) != len(points):
            raise ValueError("comet anchors must refer to different exposures")
        return cls(points, gap, slices)

    def serializable(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "gapMinutes": self.gap_minutes,
            "slices": self.slices,
            **({"anchors": [p.serializable() for p in self.anchors]} if self.anchors else {}),
        }
