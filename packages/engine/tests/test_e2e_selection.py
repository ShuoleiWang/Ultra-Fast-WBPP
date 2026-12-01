"""E2E behaviour of the unattended selection policy."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from ufwbpp.workflows.single_target import run_e2e
from ufwbpp.selection import SelectionParameters
from test_e2e import (  # noqa: F401  (fixture re-export)
    FakeSolver,
    _header,
    _request,
    _stars,
    _subpixel_shift,
    _write,
    synthetic_project,
)


def _replay_tool():
    import importlib.util

    path = Path(__file__).resolve().parents[3] / "benchmarks" / "selection_replay.py"
    spec = importlib.util.spec_from_file_location("selection_replay", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _master_hashes(output: Path) -> set[tuple[str, str]]:
    receipt = json.loads((output / "receipts" / "pixel-pipeline.json").read_text(encoding="utf-8"))
    hashes = {
        (item["kind"], item.get("sha256"))
        for item in receipt.get("outputs", [])
        if "MASTER_LIGHT" in str(item.get("kind"))
    }
    assert hashes, "pixel-pipeline receipt lists no master light outputs"
    return hashes


def test_unattended_policy_downweights_thin_evidence_and_excludes_an_off_target_light(
    tmp_path: Path, synthetic_project: dict[str, tuple[Path, ...]]
) -> None:
    # A Light re-centred off target on the main night: 1392 x 384 px off on a
    # 6252 x 4176 sensor (as on a real M31 panel), on the 128 px field.
    y, x = np.indices((128, 128), dtype=np.float64)
    response = np.clip(0.82 + 0.18 * (1.0 - ((x - 63.5) ** 2 + (y - 63.5) ** 2) / (2 * 92.0**2)), 0.72, 1.0)
    sky = _subpixel_shift(_stars((128, 128)), -1392 / 6252 * 128, -384 / 4176 * 128)
    off_target = _write(
        tmp_path / "LIGHT" / "light_R_off_target.fits",
        1014.0 + sky * response + np.random.default_rng(29).normal(0.0, 1.0, sky.shape),
        _header("Light", exposure=60.0, observed_at="2026-01-01T20:09:00Z"),
    )
    output = tmp_path / "unattended"
    request = replace(
        _request(synthetic_project, output, lights=(*synthetic_project["lights"], off_target)),
        selection=SelectionParameters(policy="unattended-v1"),
    )
    result = run_e2e(request, solver_backends=(FakeSolver(),))
    assert result.success is True
    review_path = str(synthetic_project["lights"][8].resolve(strict=True))
    assert review_path in result.passed_light_paths
    assert result.excluded_light_paths == (str(off_target.resolve(strict=True)),)

    manifest = json.loads((output / "qc" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manualReviewApprovals"]["defaultDisposition"] == "DECIDED_BY_SELECTION_POLICY"
    # Published receipts carry share-safe source paths (source/<id>/<name>),
    # so frames are matched by their file name.
    review_name = Path(review_path).name
    decisions = {Path(item["path"]).name: item for item in manifest["selection"]["frames"]}
    kept = decisions[review_name]
    assert kept["action"] == "KEEP" and kept["confidence"] == 0.5
    # The weight multiplier is the confidence times the balanced-priority PSF factor.
    assert kept["weightMultiplier"] == pytest.approx(0.5 * kept["psfFactor"])
    assert 0.5 < kept["psfFactor"] < 2.0
    assert any("GATE_INSUFFICIENT_NIGHT_BASELINE" in reason["code"] for reason in kept["reasons"])
    assert manifest["selection"]["counts"] == {"KEEP": 8, "EXCLUDE": 1, "KEEP_REDUCED_WEIGHT": 1}
    assert decisions[off_target.name]["reasons"][0]["code"] == "SEL_GUARD_GATE_FIELD_OFFSET_HARD"

    selection = json.loads((output / "qc" / "selection.json").read_text(encoding="utf-8"))
    reports = selection["counterfactual"]
    assert reports and all(report["tilesUsed"] >= 1 for report in reports.values())
    frames = [frame for report in reports.values() for frame in report["frames"]]
    assert len(frames) == 9
    assert all(isinstance(frame["deltaDepthMag"], float) for frame in frames)
    annotated = {Path(item["path"]).name: item for item in selection["frames"]}
    assert Path(annotated[review_name]["counterfactual"]["path"]).name == review_name
    assert annotated[review_name]["confidence"] == 0.5

    receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["qualityControl"]["selectionPolicy"] == "unattended-v1"
    assert receipt["qualityControl"]["selection"] == "qc/selection.json"
    # The screening record names the reason and carries a review preview.
    screened = {Path(item["path"]).name: item for item in receipt["qualityControl"]["screening"]["frames"]}
    off = screened[off_target.name]
    assert off["disposition"] == "HARD_FAIL" and off["admitted"] is False
    assert any(message.startswith("Off target: the frame covers 7") for message in off["evidence"]), off
    assert (output / off["reviewPreview"]).is_file()
    pixel = json.loads((output / "receipts" / "pixel-pipeline.json").read_text(encoding="utf-8"))
    weights = {
        Path(path).name: float(record["qualityWeight"])
        for path, record in pixel["registration"].items()
        if isinstance(record, dict) and "qualityWeight" in record
    }
    review_weight = weights[Path(review_path).name]
    others = sorted(weight for name, weight in weights.items() if name != Path(review_path).name)
    # The thin-evidence frame keeps half of its registration quality weight.
    assert review_weight < 0.75 * others[len(others) // 2]


def test_unattended_policy_is_bit_identical_when_every_frame_passes(
    tmp_path: Path, synthetic_project: dict[str, tuple[Path, ...]]
) -> None:
    """Depth priority applies no PSF factor, so an all-PASS set integrates identically."""

    legacy_output = tmp_path / "legacy"
    unattended_output = tmp_path / "unattended"
    base = _request(synthetic_project, legacy_output)
    legacy = run_e2e(base, solver_backends=(FakeSolver(),))
    unattended = run_e2e(
        replace(
            base,
            output_directory=str(unattended_output),
            selection=SelectionParameters(policy="unattended-v1", priority="depth"),
        ),
        solver_backends=(FakeSolver(),),
    )
    assert legacy.success and unattended.success
    assert legacy.passed_light_paths == unattended.passed_light_paths
    assert _master_hashes(legacy_output) == _master_hashes(unattended_output)
    selection = json.loads((unattended_output / "qc" / "selection.json").read_text(encoding="utf-8"))
    assert selection["counts"] == {"KEEP": 8, "EXCLUDE": 0, "KEEP_REDUCED_WEIGHT": 0}


def test_confirmed_harmful_frame_triggers_a_second_integration_pass(
    tmp_path: Path, synthetic_project: dict[str, tuple[Path, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frame the counterfactual confirms harmful is removed and the group integrated again."""

    import ufwbpp.workflows.integration as integration_module
    from ufwbpp.selection import policy as policy_module

    # Two candidates: at most one of them can be the group's normalization
    # reference, which the second pass must keep.
    victims = {str(synthetic_project["lights"][index].resolve(strict=True)) for index in (3, 4)}
    original_annotate = policy_module.annotate_with_counterfactual

    def rigged_annotate(decisions, report, parameters):
        annotated = original_annotate(decisions, report, parameters)
        return [
            replace(item, suggestion="EXCLUDE_CONFIRMED_HARMFUL")
            if item.path in victims and item.admitted and item.suggestion != "EXCLUDE_CONFIRMED_HARMFUL"
            else item
            for item in annotated
        ]

    monkeypatch.setattr(integration_module, "annotate_with_counterfactual", rigged_annotate)
    output = tmp_path / "second-pass"
    request = replace(
        _request(synthetic_project, output),
        selection=SelectionParameters(policy="unattended-v1", priority="depth"),
    )
    result = run_e2e(request, solver_backends=(FakeSolver(),))
    assert result.success is True
    selection = json.loads((output / "qc" / "selection.json").read_text(encoding="utf-8"))
    excluded = set(result.excluded_light_paths)
    assert excluded and excluded <= victims, selection.get("reintegration")
    assert len(result.passed_light_paths) == 8 - len(excluded)
    assert selection["integrationPasses"] == 2
    assert selection["reintegration"]["status"] == "APPLIED"
    assert {Path(item).name for item in selection["reintegration"]["excluded"]} == {Path(item).name for item in excluded}
    kept = victims - excluded
    assert {Path(item).name for item in selection["reintegration"]["keptBecause"]} == {Path(item).name for item in kept}
    # The confirming counterfactual numbers of the first pass survive in the record.
    evidence = selection["reintegration"]["passes"][0]["evidence"]
    assert {Path(item).name for item in evidence} == {Path(item).name for item in victims}
    assert all("deltaDepthMag" in item for item in evidence.values())
    decisions = {Path(item["path"]).name: item for item in selection["frames"]}
    for path in excluded:
        assert decisions[Path(path).name]["action"] == "EXCLUDE"
        assert decisions[Path(path).name]["reasons"][-1]["code"] == "SEL_COUNTERFACTUAL_CONFIRMED_HARMFUL"
    receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["qualityControl"]["passedLights"] == 8 - len(excluded)
    assert receipt["qualityControl"]["excludedLights"] == len(excluded)
    # The second pass measured only the remaining frames.
    frames = [frame for report in selection["counterfactual"].values() for frame in report["frames"]]
    assert len(frames) == 8 - len(excluded)
    assert not (output / "work").exists()


def test_region_weight_maps_weight_samples_and_are_recorded(
    tmp_path: Path, synthetic_project: dict[str, tuple[Path, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frame with a region weight map keeps its clean area at full weight and
    its blanked area contributes nothing; receipts record the map."""

    import numpy as np

    import ufwbpp.workflows.screening as screening_module
    from ufwbpp.selection.region import RegionWeightMap

    target = str(synthetic_project["lights"][3].resolve(strict=True))
    nodes = np.ones((4, 4))
    nodes[:, 0] = 0.0  # the left quarter of the field is blanked

    def synthetic_maps(results, paths=None):
        return {
            target: RegionWeightMap(
                target, 4, 4, tuple(tuple(map(float, row)) for row in nodes), 4, 0.0, 0.75, {"synthetic": 4}
            )
        }

    monkeypatch.setattr(screening_module, "region_weight_maps", synthetic_maps)
    plain_output = tmp_path / "plain"
    mapped_output = tmp_path / "mapped"
    base = _request(synthetic_project, plain_output)
    plain = run_e2e(
        replace(
            base,
            selection=SelectionParameters(policy="unattended-v1", priority="depth", region_weights=False),
        ),
        solver_backends=(FakeSolver(),),
    )
    mapped = run_e2e(
        replace(
            base,
            output_directory=str(mapped_output),
            selection=SelectionParameters(policy="unattended-v1", priority="depth", region_weights=True),
        ),
        solver_backends=(FakeSolver(),),
    )
    assert plain.success and mapped.success
    assert plain.passed_light_paths == mapped.passed_light_paths
    # The map changes the pixels of the target's group only.
    assert _master_hashes(plain_output) != _master_hashes(mapped_output)

    selection = json.loads((mapped_output / "qc" / "selection.json").read_text(encoding="utf-8"))
    assert selection["parameters"]["regionWeights"] is True
    region = selection["regionWeights"]
    assert region["algorithm"] == "region-weights-grid-v1"
    assert [Path(item["path"]).name for item in region["frames"]] == [Path(target).name]
    assert region["frames"][0]["zeroFraction"] == 0.25
    assert region["frames"][0]["nodes"][0][0] == 0.0 and region["frames"][0]["nodes"][0][3] == 1.0
    decisions = {Path(item["path"]).name: item for item in selection["frames"]}
    assert decisions[Path(target).name]["action"] == "KEEP"
    manifest = json.loads((mapped_output / "qc" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["selection"]["regionWeights"]["frames"][0]["zeroCells"] == 4

    pixel = json.loads((mapped_output / "receipts" / "pixel-pipeline.json").read_text(encoding="utf-8"))
    groups = pixel["statistics"]["integrationGroups"]
    mapped_groups = {name: record for name, record in groups.items() if record["regionWeightMaps"]}
    assert len(mapped_groups) == 1
    (record,) = mapped_groups.values()
    assert [Path(item["path"]).name for item in record["regionWeightMaps"]] == [Path(target).name]
    assert record["regionWeightMaps"][0]["frame"] == "registered"
    assert 0.0 < record["regionWeightMaps"][0]["meanWeight"] < 1.0
    assert '"regionWeights"' in json.dumps(record["integration"])
    for name, other in groups.items():
        if name not in mapped_groups:
            assert '"regionWeights"' not in json.dumps(other["integration"])
    receipt = json.loads((mapped_output / "receipt.json").read_text(encoding="utf-8"))
    executions = receipt["integration"]["ordinaryExecutions"]
    (mapped_name,) = mapped_groups
    assert executions[mapped_name]["regionWeights"]["frames"] == 1
    assert executions[mapped_name]["regionWeights"]["reducer"] in {
        "native-cpu-masked-mean-v2",
        "numpy-reference",
    }
    # The counterfactual still reports every admitted frame.
    frames = [frame for report in selection["counterfactual"].values() for frame in report["frames"]]
    assert len(frames) == 8


def test_unattended_v2_lists_every_automatic_drop_with_codes_and_a_preview(
    tmp_path: Path, synthetic_project: dict[str, tuple[Path, ...]]
) -> None:
    """The desktop contract of ``unattended-v2``: ``policy``, ``AUTO_DROP`` frames
    with ``SEL_*`` codes, a summary sentence, evidence and a preview, and the
    ``suspectChannels`` list; the singleton night is kept at full confidence."""

    import re

    y, x = np.indices((128, 128), dtype=np.float64)
    response = np.clip(0.82 + 0.18 * (1.0 - ((x - 63.5) ** 2 + (y - 63.5) ** 2) / (2 * 92.0**2)), 0.72, 1.0)
    sky = _subpixel_shift(_stars((128, 128)), -1392 / 6252 * 128, -384 / 4176 * 128)
    off_target = _write(
        tmp_path / "LIGHT" / "light_R_off_target.fits",
        1014.0 + sky * response + np.random.default_rng(29).normal(0.0, 1.0, sky.shape),
        _header("Light", exposure=60.0, observed_at="2026-01-01T20:09:00Z"),
    )
    output = tmp_path / "unattended-v2"
    request = replace(
        _request(synthetic_project, output, lights=(*synthetic_project["lights"], off_target)),
        selection=SelectionParameters(policy="unattended-v2"),
    )
    result = run_e2e(request, solver_backends=(FakeSolver(),))
    assert result.success is True
    singleton = str(synthetic_project["lights"][8].resolve(strict=True))
    assert singleton in result.passed_light_paths
    assert result.excluded_light_paths == (str(off_target.resolve(strict=True)),)

    receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
    quality = receipt["qualityControl"]
    assert quality["selectionPolicy"] == "unattended-v2"
    screening = quality["screening"]
    assert screening["policy"] == "unattended-v2"
    assert isinstance(screening["suspectChannels"], list)
    for channel in screening["suspectChannels"]:
        assert set(channel) == {"target", "filter", "codes", "summary"}
    dropped = [item for item in screening["frames"] if item.get("reason") == "AUTO_DROP"]
    assert len(dropped) == 1
    drop = dropped[0]
    assert Path(drop["path"]).name == off_target.name and drop["admitted"] is False
    assert drop["flags"] and all(re.fullmatch(r"[A-Z0-9_]+", code) for code in drop["flags"])
    assert drop["flags"][0] == "SEL_GUARD_GATE_FIELD_OFFSET_HARD"
    assert drop["summary"].endswith(".") and drop["summary"][0].isupper()
    assert 1 <= len(drop["evidence"]) <= 8
    assert (output / drop["reviewPreview"]).is_file()
    # The gate's own non-PASS frames keep their entries (the singleton night is REVIEW and admitted).
    singleton_record = next(item for item in screening["frames"] if Path(item["path"]).name == Path(singleton).name)
    assert singleton_record["disposition"] == "REVIEW" and singleton_record["admitted"] is True
    assert "reason" not in singleton_record

    manifest = json.loads((output / "qc" / "manifest.json").read_text(encoding="utf-8"))
    decisions = {Path(item["path"]).name: item for item in manifest["selection"]["frames"]}
    kept = decisions[Path(singleton).name]
    assert kept["action"] == "KEEP" and kept["confidence"] == 1.0 and kept["firm"] is False
    assert any(reason["code"].startswith("SEL_KEEP_INSUFFICIENT_EVIDENCE_") for reason in kept["reasons"])
    assert decisions[off_target.name]["firm"] is True
    # The replay tool decides the same frames from the Lights alone.
    replay = _replay_tool().record([str(path) for path in (*synthetic_project["lights"], off_target)])
    (replayed,) = replay["targets"]
    assert {
        frame["name"]: (frame["action"], frame["firm"], frame["codes"], frame["confidence"])
        for frame in replayed["frames"]
    } == {
        name: (item["action"], item["firm"], [reason["code"] for reason in item["reasons"]], item["confidence"])
        for name, item in decisions.items()
    }
    v2 = manifest["selection"]["unattendedV2"]
    assert v2["thresholds"]["algorithm"] == "unattended-selection-v2"
    assert v2["thresholds"]["transparencyFloor"] == 0.25
    assert v2["thresholds"]["gradientAmplitude"] == "not measured in-run"
    assert v2["counts"]["excludedFirm"] == 1
    assert len(v2["channels"]) == 1
    # The blink evidence the policy used is part of the result.
    assert (output / "qc" / "blink.json").is_file()

    selection = json.loads((output / "qc" / "selection.json").read_text(encoding="utf-8"))
    assert selection["unattendedV2"]["blocks"] == [] or all("outcome" in block for block in selection["unattendedV2"]["blocks"])
    assert selection["integrationPasses"] == 1
    pixel = json.loads((output / "receipts" / "pixel-pipeline.json").read_text(encoding="utf-8"))
    weights = {
        Path(path).name: float(record["qualityWeight"])
        for path, record in pixel["registration"].items()
        if isinstance(record, dict) and "qualityWeight" in record
    }
    assert len(weights) == 9 and all(weight > 0 for weight in weights.values())


def test_project_screening_aggregates_the_automatic_policy_and_suspect_channels() -> None:
    from ufwbpp.workflows.project import _project_screening

    legacy = {"screening": {"counts": {"PASS": 3}, "admitted": 3, "excluded": 0, "frames": [], "selectionPolicy": "legacy-gate"}}
    assert "policy" not in _project_screening([legacy])
    automatic = [
        {
            "screening": {
                "counts": {"PASS": 4, "REVIEW": 1},
                "admitted": 4,
                "excluded": 1,
                "frames": [{"path": "a", "reason": "AUTO_DROP", "flags": ["SEL_GUARD_OVERLAP"]}],
                "selectionPolicy": "unattended-v2",
                "policy": "unattended-v2",
                "suspectChannels": [{"target": "M 31 P1", "filter": "L", "codes": ["NO_SKY_BASELINE"], "summary": "x."}],
            }
        },
        {
            "screening": {
                "counts": {"PASS": 2},
                "admitted": 2,
                "excluded": 0,
                "frames": [],
                "selectionPolicy": "unattended-v2",
                "policy": "unattended-v2",
                "suspectChannels": [],
            }
        },
    ]
    summary = _project_screening(automatic)
    assert summary["policy"] == "unattended-v2" and summary["selectionPolicy"] == "unattended-v2"
    assert summary["suspectChannels"] == [{"target": "M 31 P1", "filter": "L", "codes": ["NO_SKY_BASELINE"], "summary": "x."}]
    assert summary["frames"][0]["reason"] == "AUTO_DROP" and summary["counts"] == {"PASS": 6, "REVIEW": 1}
