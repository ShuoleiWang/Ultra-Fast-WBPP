"""Replay the automatic screening on Lights, and list what a change flips.

``unattended-v2`` decides every Light from the Lights alone: each frame is
measured, analysed against its group, gated, flagged and decided before any
calibration or integration.  This tool runs that chain on one or more Light
folders and records every frame's decision, so that a new rule or threshold is
judged by the frames whose decision it changes:

    # what the code decides today (no calibration frames, nothing integrated)
    .venv/bin/python benchmarks/selection_replay.py record <Light folder>... \
        --output build/<set>-before.json --labels hand-selection.txt

    # after the change: the same record, then the frames that moved
    .venv/bin/python benchmarks/selection_replay.py record <Light folder>... \
        --output build/<set>-after.json --labels hand-selection.txt
    .venv/bin/python benchmarks/selection_replay.py compare \
        build/<set>-before.json build/<set>-after.json

``--labels`` names a text file with the base names of the Lights an observer
left out, one per line (``#`` starts a comment).  The record then counts where
the policy and the observer disagree, and ``compare`` says of every flip
whether it moves towards the observer's choice.

A record holds base names, never paths.  It covers the decision made from the
measurements; the leave-block-out counterfactual, which the integration
measures on pixels, is not run, and the blocks it would measure are listed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Sequence

SCHEMA = "ultra-fast-wbpp-selection-replay-v1"
LABEL_EXCLUDE = "EXCLUDE"
LABEL_KEEP = "KEEP"


def _targets(inputs: Sequence[str]) -> list[tuple[str, tuple[str, ...]]]:
    """The Lights of every target, in the order a run screens them."""

    from ufwbpp.inventory import inventory_project
    from ufwbpp.workflows.project import classify_project_layout

    layout = classify_project_layout(inventory_project(inputs))
    by_target: dict[str, set[str]] = {}
    for panel in layout.panels:
        by_target.setdefault(panel.target_key, set()).update(
            str(Path(path).resolve(strict=True)) for path in panel.light_files
        )
    return [
        (target, tuple(sorted(by_target[target], key=os.path.normcase)))
        for target in sorted(by_target)
    ]


def read_labels(path: Path) -> set[str]:
    names: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.split("#", 1)[0].strip()
        if name:
            names.add(Path(name).name)
    return names


def screen_target(
    lights: Sequence[str], *, priority: str, region_weights: bool, workers: int
) -> dict[str, Any]:
    """Run the screening stage's decision chain on one target's Lights."""

    from lightframeqc import DEFAULT_CONFIG
    from lightframeqc.analysis import analyze_measurements
    from lightframeqc.blink_flags import BlinkFlagPolicy
    from lightframeqc.measure import measure_paths
    from lightframeqc.quality_gate import GatePolicy, evaluate_quality_gate
    from ufwbpp.blink.session import blink_evidence
    from ufwbpp.quality.cache import quality_cache_directory
    from ufwbpp.selection import SelectionParameters, extract_features
    from ufwbpp.selection.region import REGION_WEIGHT_ALGORITHM, region_weight_maps
    from ufwbpp.selection.unattended_v2 import (
        POLICY_V2,
        V2_THRESHOLDS,
        blink_context,
        decide_v2,
        receipt_block,
    )

    parameters = SelectionParameters(
        policy=POLICY_V2, priority=priority, region_weights=region_weights
    )
    parameters.validate()
    gate_policy = GatePolicy()
    flags_policy = BlinkFlagPolicy()
    cache = quality_cache_directory()
    with tempfile.TemporaryDirectory(prefix="selection-replay-") as scratch:
        measurements = measure_paths(
            list(lights), scratch, DEFAULT_CONFIG, workers=workers, cache_directory=cache
        )
        _, results = analyze_measurements(
            measurements, DEFAULT_CONFIG, cache_directory=cache, workers=workers
        )
    evaluate_quality_gate(results, measurements, gate_policy)
    blink = blink_evidence(
        results,
        measurements,
        flags_policy=flags_policy,
        gate_policy=gate_policy,
        qc_config=DEFAULT_CONFIG,
    )
    features = extract_features(
        results,
        measurements,
        night_boundary_hours=gate_policy.night_boundary_hours,
        observing_timezone=DEFAULT_CONFIG.observing_timezone,
    )
    maps = region_weight_maps(results) if region_weights else {}
    decisions, summaries, blocks = decide_v2(
        features,
        parameters,
        blink_context(blink.inputs, blink.flags, blink.statistics),
        region_maps=maps,
        region_maps_unavailable=(
            None if region_weights else "region weight maps are disabled by the recipe"
        ),
    )
    names = [Path(item.path).name for item in features]
    if len(set(names)) != len(names):
        raise SystemExit("two Lights of one target share a base name; a record is keyed by base name")
    name_of = {item.path: Path(item.path).name for item in features}
    frames: list[dict[str, Any]] = []
    for item, decision in zip(features, decisions, strict=True):
        measured = item.serializable()
        measured.pop("path", None)
        region_map = maps.get(item.path)
        frames.append(
            {
                "name": name_of[item.path],
                "filter": item.filter_name,
                "night": item.night_id,
                "block": decision.block,
                "action": decision.action,
                "firm": decision.firm,
                "soft": decision.soft,
                "confidence": decision.confidence,
                "weightMultiplier": decision.weight_multiplier,
                "value": decision.value,
                "codes": [code for code, _ in decision.reasons],
                "reasons": [{"code": code, "message": message} for code, message in decision.reasons],
                "suspect": list(decision.suspect),
                "components": dict(decision.components or {}),
                "features": measured,
                "regionMapBlankFraction": None if region_map is None else region_map.zero_fraction,
                "regionMapMeanWeight": None if region_map is None else region_map.mean_weight,
            }
        )
    block = receipt_block(V2_THRESHOLDS, summaries, decisions, blocks, [])
    return {
        "frames": frames,
        "counts": block["counts"],
        "channels": [
            {key: value for key, value in channel.items() if key != "groupId"}
            for _, channel in sorted(block["channels"].items())
        ],
        "suspectBlocks": [
            {
                "name": item.name,
                "reasons": list(item.reasons),
                "frames": sorted(name_of[path] for path in item.paths),
                "medianValue": item.median_value,
                "medianSkyRatio": item.median_sky_ratio,
            }
            for item in blocks
        ],
        "identity": {
            "thresholds": block["thresholds"],
            "regionWeightAlgorithm": REGION_WEIGHT_ALGORITHM,
            "gatePolicyDigest": gate_policy.canonical_digest(),
            "flagsPolicyDigest": blink.flags_policy.canonical_digest(),
        },
    }


def _agreement(frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Where the policy and the observer's labels disagree."""

    missed = sorted(
        frame["name"]
        for frame in frames
        if frame.get("label") == LABEL_EXCLUDE and frame["action"] != LABEL_EXCLUDE
    )
    extra = sorted(
        frame["name"]
        for frame in frames
        if frame.get("label") == LABEL_KEEP and frame["action"] == LABEL_EXCLUDE
    )
    return {
        "observerExcluded": sum(1 for frame in frames if frame.get("label") == LABEL_EXCLUDE),
        "policyKeptObserverExcluded": missed,
        "policyExcludedObserverKept": extra,
    }


def record(
    inputs: Sequence[str],
    *,
    priority: str = "balanced",
    region_weights: bool = True,
    workers: int = 1,
    labels: set[str] | None = None,
) -> dict[str, Any]:
    targets: list[dict[str, Any]] = []
    seen: set[str] = set()
    for target, lights in _targets(inputs):
        screened = screen_target(
            lights, priority=priority, region_weights=region_weights, workers=workers
        )
        if labels is not None:
            for frame in screened["frames"]:
                frame["label"] = LABEL_EXCLUDE if frame["name"] in labels else LABEL_KEEP
                seen.add(frame["name"])
            screened["agreement"] = _agreement(screened["frames"])
        identity = screened.pop("identity")
        targets.append({"target": target, **screened})
    if labels is not None and labels - seen:
        raise SystemExit(
            "labels name Lights that are not in the inputs: " + ", ".join(sorted(labels - seen))
        )
    if not targets:
        raise SystemExit("the inputs hold no usable Light")
    return {
        "schema": SCHEMA,
        "policy": "unattended-v2",
        "priority": priority,
        "regionWeights": region_weights,
        "labelled": labels is not None,
        **identity,
        "targets": targets,
    }


def _index(report: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    if report.get("schema") != SCHEMA:
        raise SystemExit(f"not a {SCHEMA} record")
    return {
        (target["target"], frame["name"]): frame
        for target in report["targets"]
        for frame in target["frames"]
    }


def compare(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """The frames whose decision, reasons, weight or region weight map differ between two records."""

    old, new = _index(before), _index(after)
    flips: list[dict[str, Any]] = []
    reasons_changed: list[dict[str, Any]] = []
    weight_changed: list[dict[str, Any]] = []
    region_map_changed: list[dict[str, Any]] = []
    for key in sorted(old.keys() & new.keys()):
        was, now = old[key], new[key]
        entry = {
            "target": key[0],
            "name": key[1],
            "filter": now.get("filter"),
            "before": {"action": was["action"], "codes": was["codes"], "weightMultiplier": was["weightMultiplier"]},
            "after": {"action": now["action"], "codes": now["codes"], "weightMultiplier": now["weightMultiplier"]},
        }
        label = now.get("label", was.get("label"))
        blank_before, blank_after = was.get("regionMapBlankFraction"), now.get("regionMapBlankFraction")
        if (blank_before, was.get("regionMapMeanWeight")) != (blank_after, now.get("regionMapMeanWeight")):
            region_map_changed.append(
                {**entry, "label": label, "blankFractionBefore": blank_before, "blankFractionAfter": blank_after}
            )
        if was["action"] != now["action"]:
            entry["label"] = label
            entry["direction"] = (
                "unlabelled"
                if label is None
                else "towards the observer"
                if (now["action"] == LABEL_EXCLUDE) == (label == LABEL_EXCLUDE)
                else "away from the observer"
            )
            flips.append(entry)
        elif sorted(was["codes"]) != sorted(now["codes"]):
            reasons_changed.append(entry)
        elif abs(float(was["weightMultiplier"]) - float(now["weightMultiplier"])) > 1e-12:
            weight_changed.append(entry)
    return {
        "schema": SCHEMA + "-comparison",
        "frames": len(old.keys() & new.keys()),
        "onlyBefore": sorted(f"{target}/{name}" for target, name in old.keys() - new.keys()),
        "onlyAfter": sorted(f"{target}/{name}" for target, name in new.keys() - old.keys()),
        "identityChanged": sorted(
            key
            for key in ("priority", "regionWeights", "thresholds", "regionWeightAlgorithm", "gatePolicyDigest", "flagsPolicyDigest")
            if before.get(key) != after.get(key)
        ),
        "flips": flips,
        "reasonsChanged": reasons_changed,
        "weightChanged": weight_changed,
        "regionMapChanged": region_map_changed,
    }


def _write_new(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _print_record(report: Mapping[str, Any]) -> None:
    for target in report["targets"]:
        counts = target["counts"]
        print(
            f"{target['target']}: {len(target['frames'])} Lights, "
            f"{counts['kept']} kept, {counts['keptReducedWeight']} kept at reduced weight, "
            f"{counts['excludedFirm']} excluded (firm), {counts['excludedSoft']} excluded (soft)"
        )
        for frame in target["frames"]:
            if frame["action"] == LABEL_EXCLUDE:
                print(f"  EXCLUDE {frame['filter']:<4} {frame['name']}  {' '.join(frame['codes'])}")
        agreement = target.get("agreement")
        if agreement is not None:
            print(
                f"  observer left out {agreement['observerExcluded']}; "
                f"policy kept {len(agreement['policyKeptObserverExcluded'])} of them, "
                f"policy excluded {len(agreement['policyExcludedObserverKept'])} the observer kept"
            )
            for name in agreement["policyKeptObserverExcluded"]:
                print(f"    kept, observer excluded: {name}")
            for name in agreement["policyExcludedObserverKept"]:
                print(f"    excluded, observer kept: {name}")


def _print_comparison(result: Mapping[str, Any]) -> None:
    print(
        f"{result['frames']} Lights compared: {len(result['flips'])} decisions flipped, "
        f"{len(result['reasonsChanged'])} reasons changed, {len(result['weightChanged'])} weights changed, "
        f"{len(result['regionMapChanged'])} region weight maps changed"
    )
    if result["identityChanged"]:
        print("  identity changed: " + ", ".join(result["identityChanged"]))
    for side in ("onlyBefore", "onlyAfter"):
        if result[side]:
            print(f"  {side}: {len(result[side])} Lights")
    for entry in result["flips"]:
        print(
            f"  {entry['before']['action']} -> {entry['after']['action']}  {entry['target']} {entry['filter']} "
            f"{entry['name']}  [{entry['direction']}]  {' '.join(entry['after']['codes'])}"
        )

    def blank(value: float | None) -> str:
        return "no map" if value is None else f"{value:.1%} of the field blank"

    for entry in result["regionMapChanged"]:
        print(
            f"  map: {blank(entry['blankFractionBefore'])} -> {blank(entry['blankFractionAfter'])}  "
            f"{entry['target']} {entry['filter']} {entry['name']}  [observer: {entry['label'] or 'unlabelled'}]"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    record_parser = commands.add_parser("record", help="record the screening decision of every Light")
    record_parser.add_argument("inputs", nargs="+", help="Light files or folders")
    record_parser.add_argument("--output", required=True, help="new JSON file")
    record_parser.add_argument("--labels", help="text file with the base names an observer left out")
    record_parser.add_argument("--priority", default="balanced", choices=("depth", "balanced", "resolution"))
    record_parser.add_argument("--no-region-weights", action="store_true")
    record_parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    compare_parser = commands.add_parser("compare", help="list what differs between two records")
    compare_parser.add_argument("before")
    compare_parser.add_argument("after")
    compare_parser.add_argument("--output", help="new JSON file")
    compare_parser.add_argument(
        "--expect-no-flips", action="store_true", help="exit 1 when any decision flipped"
    )
    arguments = parser.parse_args(argv)

    if arguments.command == "record":
        output = Path(arguments.output)
        if output.exists():
            raise SystemExit(f"{output.name} exists; a record is never overwritten")
        report = record(
            arguments.inputs,
            priority=arguments.priority,
            region_weights=not arguments.no_region_weights,
            workers=max(1, arguments.workers),
            labels=read_labels(Path(arguments.labels)) if arguments.labels else None,
        )
        _write_new(output, report)
        _print_record(report)
        return 0

    result = compare(
        json.loads(Path(arguments.before).read_text(encoding="utf-8")),
        json.loads(Path(arguments.after).read_text(encoding="utf-8")),
    )
    if arguments.output:
        output = Path(arguments.output)
        if output.exists():
            raise SystemExit(f"{output.name} exists; a comparison is never overwritten")
        _write_new(output, result)
    _print_comparison(result)
    return 1 if arguments.expect_no_flips and result["flips"] else 0


if __name__ == "__main__":
    sys.exit(main())
