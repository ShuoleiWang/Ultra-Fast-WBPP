"""The screening replay tool's comparison and labels; its record against a
real run is asserted in the engine's selection E2E test."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "selection_replay", REPOSITORY / "benchmarks" / "selection_replay.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _frame(
    name: str, action: str, codes: list[str], weight: float, label: str, blank: float | None = None
) -> dict:
    return {
        "name": name,
        "filter": "R",
        "action": action,
        "codes": codes,
        "weightMultiplier": weight,
        "label": label,
        "regionMapBlankFraction": blank,
    }


def _record(tool, thresholds: dict, frames: list[dict]) -> dict:
    return {"schema": tool.SCHEMA, "thresholds": thresholds, "targets": [{"target": "t", "frames": frames}]}


def test_comparison_lists_flips_with_their_direction_and_what_else_moved(tmp_path: Path) -> None:
    tool = _load_module()
    before = _record(
        tool,
        {"rule": 1},
        [
            _frame("a.fits", "KEEP", [], 1.0, "EXCLUDE"),
            _frame("b.fits", "KEEP", [], 1.0, "KEEP"),
            _frame("c.fits", "KEEP", ["SEL_OLD"], 0.5, "KEEP"),
            _frame("d.fits", "KEEP", [], 1.0, "KEEP"),
            _frame("e.fits", "EXCLUDE", ["SEL_X"], 0.0, "EXCLUDE", blank=0.25),
            _frame("gone.fits", "KEEP", [], 1.0, "KEEP"),
        ],
    )
    after = _record(
        tool,
        {"rule": 2},
        [
            _frame("a.fits", "EXCLUDE", ["SEL_NEW"], 0.0, "EXCLUDE"),
            _frame("b.fits", "EXCLUDE", ["SEL_NEW"], 0.0, "KEEP"),
            _frame("c.fits", "KEEP", ["SEL_OTHER"], 0.5, "KEEP"),
            _frame("d.fits", "KEEP", [], 0.7, "KEEP", blank=0.004),
            _frame("e.fits", "EXCLUDE", ["SEL_X"], 0.0, "EXCLUDE", blank=0.25),
        ],
    )
    result = tool.compare(before, after)
    assert result["frames"] == 5 and result["onlyBefore"] == ["t/gone.fits"] and result["onlyAfter"] == []
    assert [(item["name"], item["direction"]) for item in result["flips"]] == [
        ("a.fits", "towards the observer"),
        ("b.fits", "away from the observer"),
    ]
    assert [item["name"] for item in result["reasonsChanged"]] == ["c.fits"]
    assert [item["name"] for item in result["weightChanged"]] == ["d.fits"]
    assert [
        (item["name"], item["blankFractionBefore"], item["blankFractionAfter"]) for item in result["regionMapChanged"]
    ] == [("d.fits", None, 0.004)]
    assert result["identityChanged"] == ["thresholds"]

    first, second = tmp_path / "before.json", tmp_path / "after.json"
    first.write_text(json.dumps(before), encoding="utf-8")
    second.write_text(json.dumps(after), encoding="utf-8")
    assert tool.main(["compare", str(first), str(second)]) == 0
    assert tool.main(["compare", str(first), str(second), "--expect-no-flips"]) == 1
    assert tool.main(["compare", str(first), str(first), "--expect-no-flips"]) == 0


def test_labels_are_base_names_and_comments_are_ignored(tmp_path: Path) -> None:
    tool = _load_module()
    labels = tmp_path / "left-out.txt"
    labels.write_text("# the cloudy night\nnight2/light_7.fits  # cloud\n\nlight_9.fits\n", encoding="utf-8")
    assert tool.read_labels(labels) == {"light_7.fits", "light_9.fits"}
