"""Transactional multi-target, mosaic, RGB/LRGB product orchestration.

The single-field :mod:`ufwbpp.workflows.single_target` executor remains the only
raw-frame science path.  This module composes it without weakening any gate:

* READY Light frames are partitioned by acquisition target and filter;
* raw calibration frames are integrated once into a shared master library;
* every target runs once with all of its filters, so the filters of one
  target are registered onto one reference frame, cropped to one common
  rectangle, and each master still completes QC through a fresh solve;
* several targets are the panels of one mosaic: the canvas is planned before
  they run, each panel integrates onto its window of it, and every filter's
  mosaic is assembled there, its canvas WCS verified on catalog stars and
  never solved blind;
* filters that share their pixel grid are published unchanged (no
  resampling); a channel on another grid is resampled onto the reference
  grid by the optional reprojection backend, before the super luminance and
  the optional RGB/LRGB cube; and
* one outer create-only directory rename is the only success commit.

A failure publishes only ``<output>.unsolved`` evidence.  A finished project
whose final rename fails is kept there too (or in its staging directory when
that rename fails as well) under a failure receipt, never deleted.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
import traceback
from typing import Any, Callable, Generator, Mapping, NamedTuple, Sequence

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

from lightframeqc.cfa import CHANNEL_NAMES, is_cfa_pattern, normalize_pattern as normalize_cfa_pattern
from lightframeqc.metadata import filter_or_filterless, grouping_keyword_root, normalize_filter
from lightframeqc.source_extraction import cached_extraction_self_test

from ..calibration.inputs import MasterMetadataOverride
from ..calibration.matching import BIAS, DARK, FLAT
from ..calibration.policy import MONO_STANDARD, workflow_receipt
from ..integrity import canonical_json_document, sha256_digest
from ..models import AssetRole, AssetStatus, FrameAsset, ProjectInventory
from ..mosaic.astrometry import PanelStars, SipFit
from ..path_budget import DETAILS_DIRECTORY, PROJECT_STAGING_SUFFIX, RUNS_DIRECTORY, target_key
from ..platform import remove_file, rename_with_retry
from ..products.color import (
    ColorProductError,
    ColorProductRequest,
    ColorProductResult,
    build_color_product,
)
from ..products.reprojection import ReprojectProvider, load_reproject_provider
from ..products.preview import render_auto_stretch_preview
from ..products.super_luminance import SUPER_LUMINANCE_ALGORITHM, SUPER_LUMINANCE_FILTER, build_super_luminance
from ..solvers.base import SolverBackend, canonical_wcs_sha256, validate_wcs_header
from ..stacking.crop import histogram_rectangle
from ..stacking.integration import CalibrationError
from .canvas import _catalog_verifier, _solve_placements
from . import comet
from .common import _fsync_directory, _rename_directory_no_replace, _safe_token, _unpublished_reason
from .contracts import IntegrationMode, ProgressEvent
from .mosaic import (
    MosaicGateError,
    MosaicStageError,
    _assemble_canvas_mosaics,
    _panel_product,
    _plan_mosaic_canvas,
)
from .registration import _build_registration_masters
from .review import bind_review_approval_selections
from .sharing import _sanitize_shareable_tree, _share_safe_value
from .single_target import (
    E2EError,
    E2ERequest,
    E2EResult,
    E2EState,
    ProgressCallback,
    ProgressStage,
    run_e2e_stages,
)
from .solve import (
    _read_image_header,
    _solution_geometry,
)
from .sources import (
    _canonical_inputs,
    _capture_sources,
    _input_frame_info,
    _stage_e2e_xisf_inputs,
    _verify_sources,
)


PROJECT_E2E_VERSION = "ultra-fast-wbpp-project-e2e-v1"
# Everything that is not a final channel, a preview or the receipt lives under
# ``DETAILS_DIRECTORY`` (named in ``path_budget`` with the other layout parts).


class ProjectE2EError(RuntimeError):
    """Stable failure at the multi-product transaction boundary."""

    def __init__(self, code: str, message: str, *, path: str | None = None) -> None:
        self.code = code
        self.path = path
        detail = f"{path}: {message}" if path else message
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True, slots=True)
class SciencePanel:
    target: str
    target_key: str
    filter_name: str
    filter_key: str
    light_files: tuple[str, ...]
    # A colour channel panel of a Bayer (OSC) Light set: the Lights' own
    # filter and the channel the panel's master carries.  None for mono.
    source_filter: str | None = None
    cfa_channel: str | None = None
    cfa_pattern: str | None = None

    @property
    def panel_id(self) -> str:
        return f"{_safe_token(self.target_key)}__{_safe_token(self.filter_key)}"

    def serializable(self) -> dict[str, Any]:
        return {
            "panelId": self.panel_id,
            "target": self.target,
            "targetKey": self.target_key,
            "filter": self.filter_name,
            "filterKey": self.filter_key,
            "lightFiles": list(self.light_files),
            **(
                {
                    "sourceFilter": self.source_filter,
                    "cfaChannel": self.cfa_channel,
                    "cfaPattern": self.cfa_pattern,
                }
                if self.cfa_channel is not None
                else {}
            ),
        }


@dataclass(frozen=True, slots=True)
class ProjectLayout:
    panels: tuple[SciencePanel, ...]

    @property
    def target_keys(self) -> tuple[str, ...]:
        return tuple(sorted({panel.target_key for panel in self.panels}))

    @property
    def filter_keys(self) -> tuple[str, ...]:
        return tuple(sorted({panel.filter_key for panel in self.panels}))

    @property
    def is_mosaic(self) -> bool:
        """Several targets of one project are the panels of one mosaic: they
        share one canvas and every filter is assembled on it."""

        return len(self.target_keys) > 1

    @property
    def target_runs(self) -> tuple[tuple[SciencePanel, tuple[SciencePanel, ...]], ...]:
        """Panels grouped per target: one multi-filter E2E run each.

        Every filter of a target is registered onto the same reference frame
        inside one run, so the filter masters share their pixel grid exactly
        and LRGB composition never has to resample them.  The group descriptor
        is a synthetic panel that carries every Light of the target.
        """

        groups: list[tuple[SciencePanel, tuple[SciencePanel, ...]]] = []
        for key in self.target_keys:
            panels = tuple(panel for panel in self.panels if panel.target_key == key)
            descriptor = SciencePanel(
                target=panels[0].target,
                target_key=key,
                filter_name="+".join(panel.filter_name for panel in panels),
                filter_key="+".join(panel.filter_key for panel in panels),
                # The colour channel panels of a Bayer Light set share their
                # Lights; the run receives each file once.
                light_files=tuple(
                    dict.fromkeys(path for panel in panels for path in panel.light_files)
                ),
            )
            groups.append((descriptor, panels))
        return tuple(groups)

    def serializable(self) -> dict[str, Any]:
        return {
            "panelCount": len(self.panels),
            "targetCount": len(self.target_keys),
            "filterCount": len(self.filter_keys),
            "targets": list(self.target_keys),
            "filters": list(self.filter_keys),
            "panels": [panel.serializable() for panel in self.panels],
        }


@dataclass(frozen=True, slots=True)
class ProjectProgressEvent(ProgressEvent):
    """Add project context without changing the single-panel event contract."""

    overall_fraction: float = 0.0
    scope: str = "project"
    project_stage: str | None = None
    panel: SciencePanel | None = None
    panel_index: int | None = None
    panel_count: int = 0

    def serializable(self) -> dict[str, Any]:
        value = ProgressEvent.serializable(self)
        value.update(overallFraction=self.overall_fraction, scope=self.scope, panelCount=self.panel_count)
        if self.project_stage is not None:
            value["stage"] = self.project_stage
        if self.panel is not None:
            value.update(panelId=self.panel.panel_id, panelTarget=self.panel.target,
                         panelFilter=self.panel.filter_name, panelIndex=self.panel_index)
        return value


class _ProjectProgress:
    """Count planned work, not elapsed time: Light-stage units plus final operations.

    Each panel stage costs its input Light count. Each final image operation
    costs one average panel's Light count; raw shared calibration counts its
    input frames. Opaque operations advance only at real stage boundaries.
    """

    def __init__(self, layout: ProjectLayout, request: E2ERequest, callback: ProgressCallback | None):
        self.layout, self.callback = layout, callback
        self.stages = tuple(stage for stage in (
            ProgressStage.INVENTORY, ProgressStage.QUALITY_CONTROL, ProgressStage.CALIBRATION,
            ProgressStage.REGISTRATION, ProgressStage.INTEGRATION, ProgressStage.DRIZZLE,
            ProgressStage.ASTROMETRY, ProgressStage.PREVIEW, ProgressStage.VERIFY, ProgressStage.PUBLISH,
        ) if stage is not ProgressStage.DRIZZLE or request.integration_mode.value == "drizzle")
        lights = sum(len(panel.light_files) for panel in layout.panels)
        image_unit = lights / len(layout.panels)
        self.run_count = len(layout.target_runs)
        mosaics = sum(sum(panel.filter_key == key for panel in layout.panels) > 1 for key in layout.filter_keys)
        self.phase_units = {
            "prepare": max(1, len(request.bias_files) + len(request.dark_files) + len(request.flat_files)),
            "mosaic": image_unit * 2 * mosaics,
            "alignment": image_unit * len(layout.filter_keys),
            "color": image_unit * (len(layout.filter_keys) + int({"r", "g", "b"}.issubset(layout.filter_keys))),
            "verify": image_unit,
            "publish": image_unit,
        }
        self.total_units = lights * len(self.stages) + sum(self.phase_units.values())
        self.completed: dict[str, float] = {}
        self.last_fraction = 0.0

    def _emit(self, event: ProgressEvent, key: str, units: float, **context: Any) -> None:
        self.completed[key] = max(self.completed.get(key, 0.0), units)
        self.last_fraction = max(self.last_fraction, min(0.99, sum(self.completed.values()) / self.total_units))
        if self.callback is not None:
            self.callback(ProjectProgressEvent(
                event.stage, event.status, event.current, event.total, event.message,
                overall_fraction=self.last_fraction, panel_count=self.run_count, **context,
            ))

    def phase(self, name: str, current: int, total: int, message: str) -> None:
        fraction = min(1.0, max(0.0, current / total)) if total else 1.0
        self._emit(ProgressEvent(ProgressStage.VERIFY, "completed" if current == total else "running",
                                 current, total, message), name, self.phase_units[name] * fraction,
                   project_stage=name)

    def panel_callback(self, index: int, panel: SciencePanel) -> ProgressCallback:
        def forward(event: ProgressEvent) -> None:
            stage = ProgressStage.PUBLISH if event.stage is ProgressStage.COMPLETE else event.stage
            key = f"panel:{panel.panel_id}:{stage.value}"
            units = self.completed.get(key, 0.0)
            if stage in self.stages:
                fraction = (min(1.0, max(0.0, event.current / event.total)) if event.total > 0
                            else 1.0 if event.status == "completed" else 0.0)
                units = len(panel.light_files) * fraction
            self._emit(replace(event, stage=stage), key, units, scope="panel", panel=panel, panel_index=index)
        return forward

    def panel_done(self, index: int, panel: SciencePanel) -> None:
        # A successfully returned, receipt-checked panel proves all its stages,
        # including runners that only emit coarse or no intermediate events.
        for stage in self.stages:
            self.completed[f"panel:{panel.panel_id}:{stage.value}"] = len(panel.light_files)
        self.panel_callback(index, panel)(ProgressEvent(ProgressStage.PUBLISH, "completed", 1, 1,
                                                       f"panel {panel.target}/{panel.filter_name} verified"))


@dataclass(frozen=True, slots=True)
class ProjectE2ERequest:
    inventory: ProjectInventory
    e2e_request: E2ERequest
    output_directory: str
    minimum_channel_alignment_coverage: float = 0.98
    channel_wcs_tolerance_pixels: float = 0.05
    # GUI/CLI REVIEW admissions as the reviewer made them: the preflight
    # Light digest and the gate-policy digest.  They are bound into full
    # approvals per target run, against that run's own request, so a project
    # with several targets or filters can admit reviewed frames too.
    review_selections: tuple[Mapping[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class ProjectE2EResult:
    success: bool
    code: str
    state: E2EState
    output_directory: str | None
    evidence_directory: str | None
    receipt_path: str
    product_paths: tuple[str, ...]
    preview_paths: tuple[str, ...]
    passed_light_paths: tuple[str, ...]
    excluded_light_paths: tuple[str, ...]
    mono_filters: tuple[str, ...] = ()
    color_product_path: str | None = None
    message: str | None = None

    def serializable(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "code": self.code,
            "state": self.state.value,
            "outputDirectory": self.output_directory,
            "evidenceDirectory": self.evidence_directory,
            "receiptPath": self.receipt_path,
            "productPaths": list(self.product_paths),
            "previewPaths": list(self.preview_paths),
            "passedLightPaths": list(self.passed_light_paths),
            "excludedLightPaths": list(self.excluded_light_paths),
            "monoFilters": list(self.mono_filters),
            "colorProductPath": self.color_product_path,
            "message": self.message,
        }


# A target run as a generator (:func:`run_e2e_stages`): a mosaic panel yields
# its measured reference stars and resumes with its placement.
PanelStages = Generator[PanelStars, tuple[SipFit, Mapping[str, Any]], E2EResult]
PanelRunner = Callable[..., PanelStages]
ColorBuilder = Callable[..., ColorProductResult]


_CALIBRATION_TARGETS = {
    "bias",
    "dark",
    "flat",
    "calibration",
    "calibrations",
    "masterbias",
    "masterdark",
    "masterflat",
}
def _normalized_token(value: str) -> str:
    return target_key(value)


def _science_target(asset: FrameAsset) -> tuple[str, str]:
    display = str(asset.target).strip()
    key = _normalized_token(display)
    if not key or key in {"unknown", "none", "unspecified"}:
        # The inventory names every Light (OBJECT, else its folder, else one
        # target for the import); only a hand-built inventory reaches this.
        raise ProjectE2EError(
            "SCIENCE_TARGET_MISSING",
            "a Light names no target: its OBJECT is missing or has no letter or digit",
            path=asset.path,
        )
    if key in _CALIBRATION_TARGETS:
        raise ProjectE2EError(
            "CALIBRATION_TARGET_AS_LIGHT",
            "a Light is labelled as a calibration target",
            path=asset.path,
        )
    return display, key


def _science_filter(asset: FrameAsset) -> tuple[str, str]:
    """A Light's filter in the one filter identity, and its key; a Light
    that names no filter is in the filterless channel."""

    canonical = filter_or_filterless(normalize_filter(asset.filter_name))
    return canonical, _normalized_token(canonical)


# Lights of one target whose pointings fall into groups farther apart than
# this fraction of the field (the shorter side) are separate mosaic panels;
# adjacent panels of a 10-15 % overlap are 0.85-0.9 of a field apart.
PANEL_CLUSTER_FIELD_FRACTION = 0.35


def _sky_clusters(lights: Sequence[FrameAsset]) -> list[list[FrameAsset]] | None:
    """Single-linkage clusters of the Lights' pointings, north first; None
    when a Light has no pointing or the field size is unknown."""

    scales = [asset.pixel_scale_arcsec for asset in lights if asset.pixel_scale_arcsec]
    if not lights or any(asset.pointing is None for asset in lights) or not scales:
        return None
    sides = [min(asset.width, asset.height) for asset in lights if asset.width > 0 and asset.height > 0]
    if not sides:
        return None
    threshold = PANEL_CLUSTER_FIELD_FRACTION * float(np.median(sides)) * float(np.median(scales)) / 3600.0
    radians = np.deg2rad(np.asarray([asset.pointing for asset in lights], dtype=np.float64))
    vectors = np.column_stack(
        (np.cos(radians[:, 1]) * np.cos(radians[:, 0]), np.cos(radians[:, 1]) * np.sin(radians[:, 0]), np.sin(radians[:, 1]))
    )
    linked = (vectors @ vectors.T) >= math.cos(math.radians(threshold))
    label = [-1] * len(lights)
    clusters: list[list[int]] = []
    for start in range(len(lights)):
        if label[start] >= 0:
            continue
        label[start] = len(clusters)
        members, frontier = [start], [start]
        while frontier:
            for neighbour in np.flatnonzero(linked[frontier.pop()]):
                if label[neighbour] < 0:
                    label[neighbour] = label[start]
                    members.append(int(neighbour))
                    frontier.append(int(neighbour))
        clusters.append(members)

    def centre(members: list[int]) -> tuple[float, float]:
        mean = vectors[members].sum(axis=0)
        return math.degrees(math.asin(mean[2] / np.linalg.norm(mean))), math.degrees(math.atan2(mean[1], mean[0])) % 360.0

    ordered = sorted(clusters, key=lambda members: (-round(centre(members)[0], 3), round(centre(members)[1], 3)))
    return [[lights[index] for index in sorted(members)] for members in ordered]


def classify_project_layout(inventory: ProjectInventory, *, split_pointings: bool = True) -> ProjectLayout:
    """Classify READY Lights into deterministic scientific target/filter panels.

    A target's Lights that point at separate parts of the sky (an unlabelled
    mosaic) become one panel per pointing cluster."""

    if not isinstance(inventory, ProjectInventory):
        raise ProjectE2EError("PROJECT_INVENTORY_INVALID", "inventory has the wrong type")
    labelled: dict[str, tuple[str, str]] = {}
    by_target: dict[str, list[FrameAsset]] = {}
    for asset in inventory.assets:
        if asset.role is not AssetRole.LIGHT or asset.status is not AssetStatus.READY:
            continue
        target, target_key = _science_target(asset)
        panel = dict(asset.grouping_keywords).get("PANEL")
        if panel is not None:
            # WBPP's PANEL keyword (PANEL_2/): one mosaic panel per value, as
            # its post-processing grouping integrates them separately.
            target = f"{target} PANEL {panel}"
            target_key = _normalized_token(target)
        labelled[asset.path] = (target, target_key)
        by_target.setdefault(target_key, []).append(asset)
    for target_key, lights in by_target.items():
        clusters = _sky_clusters(lights) if split_pointings else None
        if clusters is None or len(clusters) == 1:
            continue
        for number, members in enumerate(clusters, start=1):
            for asset in members:
                target = f"{labelled[asset.path][0]} PANEL {number}"
                labelled[asset.path] = (target, _normalized_token(target))
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for asset in inventory.assets:
        if asset.role is not AssetRole.LIGHT:
            continue
        if asset.status is not AssetStatus.READY:
            raise ProjectE2EError(
                "LIGHT_NOT_READY", "conflicted or unreadable Light cannot enter a panel", path=asset.path
            )
        target, target_key = labelled[asset.path]
        filter_name, filter_key = _science_filter(asset)
        pattern = normalize_cfa_pattern(asset.cfa_pattern)
        # A Bayer (OSC) Light yields the three colour channel panels R, G and
        # B of its target; the pixel pipeline debayers it into those groups.
        if is_cfa_pattern(pattern):
            expansions = [
                (channel, _normalized_token(channel), filter_name, channel, pattern)
                for channel in CHANNEL_NAMES
            ]
        else:
            expansions = [(filter_name, filter_key, None, None, None)]
        for panel_filter, panel_key, source_filter, channel, panel_pattern in expansions:
            group = grouped.setdefault(
                (target_key, panel_key),
                {
                    "target": target,
                    "targetKey": target_key,
                    "filter": panel_filter,
                    "filterKey": panel_key,
                    "sourceFilter": source_filter,
                    "cfaChannel": channel,
                    "cfaPattern": panel_pattern,
                    "lights": [],
                },
            )
            if (group["cfaChannel"], group["sourceFilter"], group["cfaPattern"]) != (channel, source_filter, panel_pattern):
                raise ProjectE2EError(
                    "CFA_CHANNEL_FILTER_COLLISION",
                    f"target {target} mixes a Bayer Light set with mono {panel_filter} Lights or a second "
                    "Bayer filter; one target takes one Bayer filter and no mono R/G/B filters beside it",
                    path=asset.path,
                )
            group["lights"].append(asset.path)
    if not grouped:
        raise ProjectE2EError("NO_LIGHTS", "project inventory contains no READY Lights")
    panels = tuple(
        SciencePanel(
            target=value["target"],
            target_key=value["targetKey"],
            filter_name=value["filter"],
            filter_key=value["filterKey"],
            light_files=tuple(sorted(value["lights"], key=str.casefold)),
            source_filter=value["sourceFilter"],
            cfa_channel=value["cfaChannel"],
            cfa_pattern=value["cfaPattern"],
        )
        for _, value in sorted(grouped.items())
    )
    return ProjectLayout(panels)


def project_requires_orchestration(inventory: ProjectInventory) -> bool:
    """Whether ``run`` hands the inventory to the project workflow: only a
    mosaic.  One target keeps the single-target ``run`` contract; an explicit
    ``run-project`` still makes RGB of a one-target multi-filter set."""

    return classify_project_layout(inventory).is_mosaic



def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    data = canonical_json_document(value)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _artifact(path: Path, root: Path, kind: str, *, digests: Mapping[Path, str] | None = None) -> dict[str, Any]:
    info = path.stat()
    digest = digests.get(path) if digests is not None else None
    return {
        "path": path.relative_to(root).as_posix(),
        "relativePath": path.relative_to(root).as_posix(),
        "kind": kind,
        "sha256": digest if digest is not None else sha256_digest(path),
        "sizeBytes": info.st_size,
    }


def _sha256_many(paths: Sequence[Path], *, workers: int = 4) -> dict[Path, str]:
    """Digest independent files concurrently; hashing releases the GIL, so the
    final products (a gigabyte-scale RGB cube beside the masters) overlap."""

    unique = list(dict.fromkeys(paths))
    if len(unique) <= 1 or workers <= 1:
        return {path: sha256_digest(path) for path in unique}
    with ThreadPoolExecutor(max_workers=min(workers, len(unique)), thread_name_prefix="ufwbpp-digest") as pool:
        return dict(zip(unique, pool.map(sha256_digest, unique), strict=True))


def _screening_record(receipt_path: Path, staging: Path, target: str) -> dict[str, Any] | None:
    """The run's screening summary with preview paths relative to the project."""

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    screening = receipt.get("qualityControl", {}).get("screening")
    if not isinstance(screening, Mapping):
        return None
    run_root = receipt_path.parent.relative_to(staging).as_posix()
    frames = []
    for frame in screening.get("frames", []):
        if not isinstance(frame, Mapping):
            continue
        preview = frame.get("reviewPreview")
        frames.append(
            {
                **frame,
                "target": target,
                "reviewPreview": f"{run_root}/{preview}" if isinstance(preview, str) else None,
            }
        )
    record = {
        "target": target,
        "counts": dict(screening.get("counts", {})),
        "admitted": screening.get("admitted"),
        "excluded": screening.get("excluded"),
        "frames": frames,
        "selectionPolicy": receipt.get("qualityControl", {}).get("selectionPolicy"),
    }
    if "policy" in screening:
        # The automatic policy's record: its id and the channels to look at.
        record["policy"] = screening.get("policy")
        record["suspectChannels"] = [
            {**item, "target": item.get("target") or target}
            for item in screening.get("suspectChannels", [])
            if isinstance(item, Mapping)
        ]
    return record


def _project_screening(subruns: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Screening across every target run: totals plus the frames needing a decision."""

    counts: dict[str, int] = {}
    frames: list[dict[str, Any]] = []
    admitted = 0
    excluded = 0
    policies: list[str] = []
    automatic: list[str] = []
    suspect: list[dict[str, Any]] = []
    for record in subruns:
        screening = record.get("screening")
        if not isinstance(screening, Mapping):
            continue
        for key, value in screening.get("counts", {}).items():
            counts[key] = counts.get(key, 0) + int(value)
        admitted += int(screening.get("admitted") or 0)
        excluded += int(screening.get("excluded") or 0)
        frames.extend(screening.get("frames", []))
        policy = screening.get("selectionPolicy")
        if isinstance(policy, str) and policy not in policies:
            policies.append(policy)
        if "policy" in screening:
            if screening["policy"] not in automatic:
                automatic.append(screening["policy"])
            suspect.extend(screening.get("suspectChannels", []))
    summary = {
        "counts": counts,
        "admitted": admitted,
        "excluded": excluded,
        "frames": frames,
        # Every run of a project shares the request's policy; None until a
        # run has reported one.
        "selectionPolicy": policies[0] if len(policies) == 1 else None,
    }
    if automatic:
        summary["policy"] = automatic[0] if len(automatic) == 1 else None
        summary["suspectChannels"] = suspect
    return summary


def _accepted_quality(receipt_path: Path, filter_name: str) -> dict[str, Any]:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    filters = receipt.get("astrometry", {}).get("filters", {})
    record = filters.get(filter_name)
    if not isinstance(record, Mapping):
        raise ProjectE2EError(
            "PANEL_ASTROMETRY_EVIDENCE_MISSING",
            f"panel receipt has no astrometry record for {filter_name}",
        )
    attempts = record.get("attempts")
    accepted = (
        next(
            (
                item
                for item in reversed(attempts)
                if isinstance(item, Mapping) and item.get("accepted") is True
            ),
            None,
        )
        if isinstance(attempts, list)
        else None
    )
    quality = (
        accepted.get("result", {}).get("astrometricQuality")
        if isinstance(accepted, Mapping)
        else None
    )
    if not isinstance(quality, Mapping) or quality.get("catalogManaged") is not True:
        raise ProjectE2EError(
            "PANEL_ASTROMETRY_EVIDENCE_MISSING",
            "panel final product lacks managed catalog correspondence evidence",
        )
    return dict(quality)


def _astrometry_gui_evidence(path: Path, quality: Mapping[str, Any]) -> dict[str, Any]:
    try:
        header, shape = _read_image_header(path)
    except E2EError:
        with fits.open(path, mode="readonly", memmap=True, checksum=True) as hdul:
            hdu = next(
                (item for item in hdul
                 if item.data is not None and item.data.ndim == 3 and item.data.shape[0] == 3),
                None,
            )
            if hdu is None:
                raise ProjectE2EError(
                    "FINAL_PRODUCT_GEOMETRY_INVALID", "expected a mono image or three-plane RGB cube", path=str(path)
                )
            header = hdul[0].header.copy()
            if hdu is not hdul[0]:
                header.extend(hdu.header, update=True, strip=True)
            shape = tuple(int(value) for value in hdu.data.shape[-2:])
    # A linear RGB product has NAXIS=3, but its sky coordinates and SIP
    # distortion describe only the two spatial axes. Select those axes before
    # constructing WCS; .celestial alone runs too late for SIP validation.
    try:
        spatial_wcs = WCS(header, naxis=2, relax=False).celestial
        if spatial_wcs.pixel_n_dim != 2 or not spatial_wcs.has_celestial:
            raise ValueError("the selected spatial axes are not a two-dimensional celestial WCS")
        spatial_header = spatial_wcs.to_header(relax=True)
    except Exception as error:
        raise ProjectE2EError("FINAL_PRODUCT_WCS_INVALID", str(error), path=str(path)) from error
    validation = validate_wcs_header(spatial_header, image_shape=shape)
    if not validation.valid:
        raise ProjectE2EError("FINAL_PRODUCT_WCS_INVALID", validation.message, path=str(path))
    geometry = _solution_geometry(spatial_header, shape)
    return {
        **dict(quality),
        "referenceFrame": str(header.get("RADESYS", "ICRS") or "ICRS"),
        "projection": str(header.get("CTYPE1", "RA---TAN")).upper().split("---")[-1].split("-")[0],
        "wcsSha256": canonical_wcs_sha256(spatial_header),
        "centerRaDegrees": geometry["centerRaDegrees"],
        "centerDecDegrees": geometry["centerDecDegrees"],
        "pixelScaleArcsec": geometry["pixelScaleArcsec"],
        "rotationDegrees": geometry["rotationDegrees"],
        "imageShape": geometry["imageShape"],
        "state": "SOLVED",
    }


def _validate_request(request: ProjectE2ERequest) -> tuple[Path, Path, ProjectLayout]:
    if not isinstance(request, ProjectE2ERequest):
        raise ProjectE2EError("PROJECT_REQUEST_INVALID", "request has the wrong type")
    layout = classify_project_layout(request.inventory, split_pointings=request.e2e_request.comet is None)
    coadd = request.e2e_request.pipeline_parameters.proper_coaddition
    if layout.is_mosaic and coadd.enabled and coadd.mode == "stable":
        raise ProjectE2EError(
            "MOSAIC_PROPER_COADDITION_UNSUPPORTED",
            "proper coaddition of mosaic panels is not supported",
        )
    output = Path(request.output_directory).expanduser().resolve(strict=False)
    evidence = output.with_name(output.name + ".unsolved")
    for path, code in ((output, "OUTPUT_EXISTS"), (evidence, "FAILURE_OUTPUT_EXISTS")):
        if os.path.lexists(path):
            raise ProjectE2EError(code, "destination must be new", path=str(path))
    if Path(request.e2e_request.output_directory).expanduser().resolve(strict=False) != output:
        raise ProjectE2EError(
            "PROJECT_OUTPUT_MISMATCH",
            "outer output and base E2E output must name the same directory",
        )
    base_lights = {
        str(path)
        for path in _canonical_inputs(request.e2e_request.light_files, "LIGHT", required=True)
    }
    inventory_lights = {path for panel in layout.panels for path in panel.light_files}
    if base_lights != inventory_lights:
        raise ProjectE2EError(
            "PROJECT_LIGHT_SET_MISMATCH",
            "base E2E request Lights do not match the inventory panel partition",
        )
    if request.e2e_request.review_approvals and len(layout.panels) != 1:
        raise ProjectE2EError(
            "PROJECT_REVIEW_APPROVAL_SCOPE_UNSUPPORTED",
            "pre-bound REVIEW approvals are supported only when the project contains one target/filter panel; pass review selections instead",
        )
    if request.e2e_request.review_approvals and request.review_selections:
        raise ProjectE2EError(
            "PROJECT_REVIEW_APPROVAL_SCOPE_UNSUPPORTED",
            "a project request carries either pre-bound approvals or review selections, not both",
        )
    if request.e2e_request.explicit_selection is not None and request.review_selections:
        raise ProjectE2EError(
            "SELECTION_POLICY_CONFLICT",
            "a project request carries either an explicit selection or review selections, not both",
        )
    digest_pattern = re.compile(r"^sha256:[0-9a-f]{64}$")
    seen_selection_digests: set[str] = set()
    for position, selection in enumerate(request.review_selections):
        if (
            not isinstance(selection, Mapping)
            or set(selection) != {"sourceSha256", "gatePolicyDigest"}
            or any(not isinstance(value, str) or digest_pattern.fullmatch(value) is None for value in selection.values())
            or selection["sourceSha256"] in seen_selection_digests
        ):
            raise ProjectE2EError(
                "REVIEW_SELECTION_INVALID",
                f"review selection {position} must carry unique lowercase sourceSha256/gatePolicyDigest values",
            )
        seen_selection_digests.add(selection["sourceSha256"])
    numeric = {
        "minimum_channel_alignment_coverage": request.minimum_channel_alignment_coverage,
        "channel_wcs_tolerance_pixels": request.channel_wcs_tolerance_pixels,
    }
    for name, value in numeric.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0
        ):
            raise ProjectE2EError("PROJECT_GATE_INVALID", f"{name} must be finite and positive")
    if not 0.9 <= request.minimum_channel_alignment_coverage <= 1.0:
        raise ProjectE2EError(
            "PROJECT_GATE_INVALID",
            "minimum_channel_alignment_coverage must be in [0.9, 1]",
        )
    return output, evidence, layout


def _all_sources(request: E2ERequest) -> tuple[Any, ...]:
    grouped = (
        ("LIGHT", request.light_files),
        ("FLAT", request.flat_files),
        ("DARK", request.dark_files),
        ("BIAS", request.bias_files),
        ("MASTER_BIAS", request.master_bias_files),
        ("MASTER_DARK", request.master_dark_files),
        ("MASTER_FLAT", request.master_flat_files),
    )
    flattened: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for role, values in grouped:
        for path in _canonical_inputs(values, role, required=False):
            key = os.path.normcase(str(path))
            if key in seen:
                raise ProjectE2EError("INPUT_ROLE_OVERLAP", "one source appears more than once", path=str(path))
            seen.add(key)
            flattened.append((role, path))
    return tuple(_capture_sources(flattened, workers=max(1, int(request.workers))))


def _build_shared_calibration(
    base: E2ERequest,
    root: Path,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[MasterMetadataOverride, ...],
    dict[str, Any],
]:
    """Build raw calibration only once and return supplied-master inputs."""

    raw_present = bool(base.bias_files or base.dark_files or base.flat_files)
    if not raw_present:
        receipt = {
            "schemaVersion": 1,
            "stage": "shared-calibration-library",
            "calibrationPolicy": workflow_receipt(base.pipeline_parameters.calibration_workflow),
            "mode": "REUSED_SUPPLIED_MASTERS",
            "masterBiasFiles": list(base.master_bias_files),
            "masterDarkFiles": list(base.master_dark_files),
            "masterFlatFiles": list(base.master_flat_files),
            "rawIntegrationCount": 0,
        }
        _write_json(root / "receipt.json", receipt)
        return (
            base.master_bias_files,
            base.master_dark_files,
            base.master_flat_files,
            (),
            receipt,
        )

    raw_groups = (
        ("BIAS", _canonical_inputs(base.bias_files, "BIAS", required=False)),
        ("DARK", _canonical_inputs(base.dark_files, "DARK", required=False)),
        ("FLAT", _canonical_inputs(base.flat_files, "FLAT", required=False)),
        (
            "MASTER_BIAS",
            _canonical_inputs(base.master_bias_files, "MASTER_BIAS", required=False),
        ),
        (
            "MASTER_DARK",
            _canonical_inputs(base.master_dark_files, "MASTER_DARK", required=False),
        ),
        (
            "MASTER_FLAT",
            _canonical_inputs(base.master_flat_files, "MASTER_FLAT", required=False),
        ),
    )
    staged, aliases, conversions, _ = _stage_e2e_xisf_inputs(
        raw_groups, root / "pixel-inputs", base.pipeline_parameters
    )
    calibration = _build_registration_masters(
        biases=staged["BIAS"],
        darks=staged["DARK"],
        flats=staged["FLAT"],
        supplied_biases=staged["MASTER_BIAS"],
        supplied_darks=staged["MASTER_DARK"],
        supplied_flats=staged["MASTER_FLAT"],
        lights=_canonical_inputs(base.light_files, "LIGHT", required=True),
        directory=root / "masters",
        # The library serves every Light of the project, before screening.
        # Whether an admitted Light has the calibration the recipe requires
        # is decided in its target run, on the Lights that run integrates.
        pipeline_parameters=replace(base.pipeline_parameters, required_calibration=()),
        source_aliases=aliases,
        xisf_conversions=conversions,
    )
    def master_source(value: str) -> str:
        # Reused XISF masters were decoded only for this shared build. Their
        # metadata overrides bind the original content, and each panel must
        # establish its own conversion evidence from that same source. Newly
        # generated masters have no alias and retain their derived identity.
        return str(aliases.get(str(Path(value)), Path(value)))

    raw_receipt = calibration.receipt
    generated_root = (root / "masters").resolve(strict=True)

    def raw_info(path: Path) -> Any:
        original = aliases.get(str(path), path)
        return _input_frame_info(
            path,
            base.pipeline_parameters,
            override_identity_path=original,
        )

    def generated_override(
        generated: Path,
        reference: Any,
        *,
        bias_included: bool | None,
        declare_additive_numeric_domain: bool,
        grouping_keywords: tuple[tuple[str, str], ...],
    ) -> MasterMetadataOverride:
        if reference.temperature_celsius is None and base.pipeline_parameters.calibration_workflow != MONO_STANDARD:
            raise ProjectE2EError(
                "RAW_MASTER_METADATA_MISSING",
                "shared generated-master metadata requires a known raw reference temperature; no value can be inferred safely",
                path=reference.path,
            )
        return MasterMetadataOverride(
            source_sha256=sha256_digest(generated),
            camera=reference.camera,
            gain=reference.gain,
            offset=reference.offset,
            binning_x=reference.binning_x,
            binning_y=reference.binning_y,
            filter_name=reference.filter_name,
            cfa_pattern=reference.cfa_pattern,
            readout_mode=reference.readout_mode,
            temperature_celsius=reference.temperature_celsius,
            exposure_seconds=reference.exposure_seconds,
            bias_included=bias_included,
            numeric_domain=(
                (
                    "NORMALIZED_UNIT"
                    if reference.numeric_domain == "NORMALIZED_UNIT"
                    else "SENSOR_CODE"
                )
                if declare_additive_numeric_domain
                else None
            ),
            normalized_unit_scale=(
                reference.normalized_unit_scale
                if declare_additive_numeric_domain
                else None
            ),
            grouping_keywords=grouping_keywords,
        )

    # Every master a Light of the project uses, one per calibration group:
    # a generated one carries its group's metadata and grouping keywords in a
    # content-bound override, a supplied one keeps its own path.
    trusted_generated: list[MasterMetadataOverride] = []
    outputs: dict[str, list[str]] = {BIAS: [], DARK: [], FLAT: []}
    for kind in (BIAS, DARK, FLAT):
        for key in sorted(calibration.match.used(kind)):
            group = calibration.match.groups[kind][key]
            master = calibration.masters[(kind, key)]
            resolved = master.resolve(strict=True)
            if group.supplied_master or not resolved.is_relative_to(generated_root):
                outputs[kind].append(master_source(str(master)))
                continue
            outputs[kind].append(str(resolved))
            trusted_generated.append(
                generated_override(
                    resolved,
                    raw_info(Path(group.members[0])),
                    bias_included=True if kind == DARK else None,
                    declare_additive_numeric_domain=kind != FLAT,
                    grouping_keywords=group.traits.keywords,
                )
            )
    master_biases = tuple(outputs[BIAS])
    master_darks = tuple(outputs[DARK])
    master_flats = tuple(outputs[FLAT])
    receipt = {
        "schemaVersion": 1,
        "stage": "shared-calibration-library",
        "mode": "BUILT_ONCE_OR_REUSED",
        "rawIntegrationCount": 1,
        "registrationCalibration": raw_receipt,
        "masterBiasFiles": list(master_biases),
        "masterDarkFiles": list(master_darks),
        "masterFlatFiles": list(master_flats),
        "trustedGeneratedMasterOverrides": [
            {
                **item.serializable(),
                "trustBoundary": "UFWBPP_SHARED_CALIBRATION_OUTPUT",
            }
            for item in trusted_generated
        ],
    }
    _write_json(root / "receipt.json", receipt)
    return master_biases, master_darks, master_flats, tuple(trusted_generated), receipt


def _find_filter_products(result: E2EResult, expected_filters: Sequence[str]) -> dict[str, Path]:
    """Bind one solved master to each expected filter of a target run."""

    if not result.success or result.state is not E2EState.SOLVED:
        raise ProjectE2EError(
            result.code,
            "target subrun did not publish solved products",
            path=result.evidence_directory,
        )
    paths = [Path(path).resolve(strict=True) for path in result.product_paths]
    if len(paths) != len(expected_filters):
        raise ProjectE2EError(
            "PANEL_PRODUCT_MULTIPLICITY_INVALID",
            f"one target must produce exactly one master per filter "
            f"({len(expected_filters)}), found {len(paths)}",
        )
    products: dict[str, Path] = {}
    for path in paths:
        header, shape = _read_image_header(path)
        validation = validate_wcs_header(header, image_shape=shape)
        if not validation.valid or header.get("OAFSTATE") != "SOLVED" or header.get("OAFWCS") != "SOLVED":
            raise ProjectE2EError(
                "PANEL_PRODUCT_NOT_SOLVED",
                f"{validation.code}: {validation.message}",
                path=str(path),
            )
        observed = filter_or_filterless(normalize_filter(header.get("FILTER")))
        if observed not in expected_filters or observed in products:
            raise ProjectE2EError(
                "PANEL_PRODUCT_FILTER_MISMATCH",
                f"expected one master for each of {list(expected_filters)}, found {header.get('FILTER')!r}",
                path=str(path),
            )
        products[observed] = path
    return products


def _supports_keyword(function: Callable[..., Any], name: str) -> bool:
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD or parameter.name == name
        for parameter in parameters
    )


def _source_identity(path: Path) -> dict[str, Any]:
    info = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(info.st_mode):
        raise ProjectE2EError("PRODUCT_SOURCE_INVALID", "expected a regular file", path=str(path))
    return {
        "path": str(path),
        "sha256": sha256_digest(path),
        "sizeBytes": info.st_size,
        "mtimeNs": info.st_mtime_ns,
        "device": info.st_dev,
        "inode": info.st_ino,
    }


def _five_point_pixel_error(reference: Path, source: Path) -> tuple[float, tuple[int, int], tuple[int, int]]:
    reference_header, reference_shape = _read_image_header(reference)
    source_header, source_shape = _read_image_header(source)
    reference_wcs = WCS(reference_header, relax=False).celestial
    source_wcs = WCS(source_header, relax=False).celestial
    height, width = source_shape
    points = np.asarray(
        [
            [0.0, 0.0],
            [width - 1.0, 0.0],
            [0.0, height - 1.0],
            [width - 1.0, height - 1.0],
            [(width - 1.0) / 2.0, 0.0],
            [(width - 1.0) / 2.0, height - 1.0],
            [0.0, (height - 1.0) / 2.0],
            [width - 1.0, (height - 1.0) / 2.0],
            [(width - 1.0) / 2.0, (height - 1.0) / 2.0],
        ],
        dtype=np.float64,
    )
    sky = source_wcs.all_pix2world(points, 0)
    projected = reference_wcs.all_world2pix(sky, 0)
    if not np.all(np.isfinite(projected)):
        return math.inf, reference_shape, source_shape
    return float(np.max(np.abs(projected - points))), reference_shape, source_shape


def _publish_file(source: Path, destination: Path) -> str:
    """Expose ``source`` at ``destination`` without a second copy on disk.

    Final products are the run-level masters and color files byte for byte,
    so they are hard links wherever the volume allows one; a volume without
    hard links gets a verified copy.  Returns the mode used.  ``destination``
    is create-only either way.
    """

    try:
        os.link(source, destination)
    except FileExistsError:
        raise
    except OSError:
        with source.open("rb") as input_stream, destination.open("xb") as output_stream:
            shutil.copyfileobj(input_stream, output_stream, length=4 * 1024 * 1024)
            output_stream.flush()
            os.fsync(output_stream.fileno())
        if sha256_digest(source) != sha256_digest(destination):
            raise ProjectE2EError(
                "ARTIFACT_HASH_MISMATCH", "published product differs from its source", path=str(destination)
            )
        return "COPY"
    # Solver outputs are born private (0600, from a temporary file); a final
    # product gets the permissions a file created here would have.
    os.chmod(destination, 0o666 & ~_current_umask())
    return "HARDLINK"


def _current_umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _channel_sky_overlap(reference: Path, source: Path) -> dict[str, Any]:
    """Screen sky displacement independently of pixel-axis rotation or parity.

    This is a coarse preflight only. The actual reprojection footprint must
    still pass the stricter full-resolution channel coverage requirement.
    """
    reference_header, reference_shape = _read_image_header(reference)
    source_header, source_shape = _read_image_header(source)
    reference_wcs = WCS(reference_header, relax=False).celestial
    source_wcs = WCS(source_header, relax=False).celestial
    rh, rw = reference_shape
    sh, sw = source_shape
    reference_center = reference_wcs.pixel_to_world((rw - 1) / 2, (rh - 1) / 2)
    source_center = source_wcs.pixel_to_world((sw - 1) / 2, (sh - 1) / 2)
    center_separation = float(reference_center.separation(source_center).degree)
    reference_edges = reference_wcs.pixel_to_world(
        np.asarray([0.0, rw - 1.0, (rw - 1) / 2, (rw - 1) / 2]),
        np.asarray([(rh - 1) / 2, (rh - 1) / 2, 0.0, rh - 1.0]),
    )
    reference_span = max(
        float(reference_edges[0].separation(reference_edges[1]).degree),
        float(reference_edges[2].separation(reference_edges[3]).degree),
    )
    # Retain the quarter-field gross-displacement bound, now in sky angles.
    maximum_center_separation = 0.25 * reference_span
    xx, yy = np.meshgrid(np.linspace(0, rw - 1, 9), np.linspace(0, rh - 1, 9))
    sky = reference_wcs.all_pix2world(np.column_stack((xx.ravel(), yy.ravel())), 0)
    projected = source_wcs.all_world2pix(sky, 0, quiet=True)
    inside = (
        np.isfinite(projected).all(axis=1)
        & (projected[:, 0] >= -0.5)
        & (projected[:, 0] <= sw - 0.5)
        & (projected[:, 1] >= -0.5)
        & (projected[:, 1] <= sh - 0.5)
    )
    return {
        "centerSeparationDegrees": center_separation,
        "referenceAngularSpanDegrees": reference_span,
        "maximumCenterSeparationDegrees": maximum_center_separation,
        "footprintSampleCount": int(inside.size),
        "overlappingFootprintSamples": int(np.count_nonzero(inside)),
        "sampledReferenceCoverageFraction": float(np.mean(inside)),
    }


def _align_channel(
    source: Path,
    reference: Path,
    destination: Path,
    *,
    filter_name: str,
    reference_filter: str,
    provider: ReprojectProvider | None,
    tolerance_pixels: float,
    minimum_coverage: float,
) -> dict[str, Any]:
    source_identity = _source_identity(source)
    reference_identity = _source_identity(reference)
    error, reference_shape, source_shape = _five_point_pixel_error(reference, source)
    if source_shape == reference_shape and error <= tolerance_pixels:
        publication = _publish_file(source, destination)
        return {
            "filter": filter_name,
            "mode": "EXACT_GEOMETRY_COPY",
            "referenceFilter": reference_filter,
            "wcsProvenance": "INDEPENDENT_SOLVE",
            "publication": publication,
            "maximumFivePointErrorPixels": error,
            "maximumNinePointResidualPixels": error,
            "sampleCount": 9,
            "coverageFraction": 1.0,
            "source": source_identity,
            "reference": reference_identity,
            "output": _source_identity(destination),
        }

    sky_overlap = _channel_sky_overlap(reference, source)
    separation = sky_overlap["centerSeparationDegrees"]
    maximum_separation = sky_overlap["maximumCenterSeparationDegrees"]
    if (
        not math.isfinite(error)
        or not math.isfinite(separation)
        or not math.isfinite(maximum_separation)
        or maximum_separation <= 0
        or separation > maximum_separation
        or sky_overlap["overlappingFootprintSamples"] == 0
    ):
        raise ProjectE2EError(
            "CHANNEL_WCS_GROSS_MISMATCH",
            f"{filter_name} sky center differs by {separation:.6g} degrees from "
            f"{reference_filter} (maximum {maximum_separation:.6g}); "
            f"{sky_overlap['overlappingFootprintSamples']}/"
            f"{sky_overlap['footprintSampleCount']} reference footprint samples overlap",
            path=str(source),
        )

    # Only a channel on another grid needs the optional backend.
    if provider is None:
        provider, reason = load_reproject_provider()
        if provider is None:
            raise ProjectE2EError(
                "CHANNEL_ALIGNMENT_BACKEND_UNAVAILABLE",
                f"{filter_name} is not on the grid of {reference_filter}: {reason}",
            )
    function = provider.reproject_function
    if not callable(function):
        raise ProjectE2EError(
            "CHANNEL_ALIGNMENT_BACKEND_UNAVAILABLE",
            "channel grids differ and no per-image reprojection backend is available",
        )
    source_header, _ = _read_image_header(source)
    reference_header, _ = _read_image_header(reference)
    with fits.open(source, mode="readonly", memmap=False, checksum=True) as hdul:
        source_hdu = next(item for item in hdul if item.data is not None and item.data.ndim == 2)
        source_data = np.asarray(source_hdu.data, dtype=np.float32).copy()
    source_wcs = WCS(source_header, relax=False).celestial
    reference_wcs = WCS(reference_header, relax=False).celestial
    kwargs: dict[str, Any] = {}
    if _supports_keyword(function, "shape_out"):
        kwargs["shape_out"] = reference_shape
    if _supports_keyword(function, "return_footprint"):
        kwargs["return_footprint"] = True
    try:
        raw = function((source_data, source_wcs), reference_wcs, **kwargs)
    except Exception as error_value:
        raise ProjectE2EError("CHANNEL_ALIGNMENT_FAILED", str(error_value), path=str(source)) from error_value
    if not isinstance(raw, tuple) or len(raw) != 2:
        raise ProjectE2EError("CHANNEL_ALIGNMENT_INVALID", "backend must return science and footprint")
    science = np.asarray(raw[0], dtype=np.float32)
    footprint = np.asarray(raw[1], dtype=np.float32)
    if science.shape != reference_shape or footprint.shape != reference_shape:
        raise ProjectE2EError("CHANNEL_ALIGNMENT_INVALID", "backend returned the wrong geometry")
    covered = footprint > 0
    fraction = float(np.count_nonzero(covered) / footprint.size)
    if fraction < minimum_coverage or not np.all(np.isfinite(science[covered])):
        raise ProjectE2EError(
            "CHANNEL_ALIGNMENT_COVERAGE_FAILED",
            f"{filter_name} alignment coverage {fraction:.6g} is below {minimum_coverage:.6g}",
        )
    science = science.copy()
    science[~covered] = np.nan
    header = reference_wcs.to_header(relax=True)
    for key in ("OBJECT", "INSTRUME"):
        if key in source_header:
            header[key] = source_header[key]
    header["FILTER"] = filter_name
    header["OAFSTATE"] = "SOLVED"
    header["OAFWCS"] = "SOLVED"
    header["OAFPROD"] = "ALIGNED_MONO"
    header["OAFALGN"] = (reference_filter, "Color reference filter")
    header["OAFWCSPR"] = ("REPROJECTED_INDEPENDENT_SOLVE", "WCS provenance of this grid")
    header.add_history("Ultra-Fast WBPP: independently solved mono reprojected to solved color reference grid")
    fits.writeto(destination, science, header, overwrite=False, checksum=True)
    validation = validate_wcs_header(header, image_shape=reference_shape)
    if not validation.valid:
        raise ProjectE2EError("CHANNEL_ALIGNMENT_WCS_INVALID", validation.message)
    output_error, output_reference_shape, output_shape = _five_point_pixel_error(
        reference, destination
    )
    if (
        output_reference_shape != output_shape
        or not math.isfinite(output_error)
        or output_error > tolerance_pixels
    ):
        raise ProjectE2EError(
            "CHANNEL_ALIGNMENT_WCS_RESIDUAL_FAILED",
            f"aligned {filter_name} grid differs from reference by {output_error:.6g} pixels",
        )
    return {
        "filter": filter_name,
        "mode": "REPROJECTED_INDEPENDENT_SOLVE",
        "referenceFilter": reference_filter,
        "wcsProvenance": "REPROJECTED_INDEPENDENT_SOLVE",
        "backendId": provider.backend_id,
        "backendVersion": provider.version,
        "maximumFivePointErrorPixelsBeforeAlignment": error,
        "maximumNinePointResidualPixelsBeforeAlignment": error,
        "maximumNinePointResidualPixelsAfterAlignment": output_error,
        "sampleCount": 9,
        "coverageFraction": fraction,
        "skyOverlapPreflight": sky_overlap,
        "source": source_identity,
        "reference": reference_identity,
        "output": _source_identity(destination),
        "propagatedWorkingMosaicUsedAsSolution": False,
    }


def _crop_final_channels(
    channels: Mapping[str, Path],
    *,
    minimum_retained_fraction: float,
    max_memory_bytes: int,
) -> dict[str, Any]:
    """Crop staged channels to the largest rectangle with finite common support.

    Reprojection encodes missing footprint as NaN. Scan that actual support,
    including luminance, without applying any brightness threshold. The same
    integer translation is applied to every channel's WCS (including the SIP
    reference pixel); no resampling or pixel replacement takes place here.
    """
    if not channels:
        raise ProjectE2EError("FINAL_AUTOCROP_EMPTY", "no final channels")
    if not 0 < minimum_retained_fraction <= 1:
        raise ProjectE2EError("FINAL_AUTOCROP_INVALID", "minimum retained fraction must be in (0, 1]")
    headers_shapes = {key: _read_image_header(path) for key, path in channels.items()}
    shape = next(iter(headers_shapes.values()))[1]
    if any(item[1] != shape for item in headers_shapes.values()):
        raise ProjectE2EError("FINAL_AUTOCROP_GEOMETRY_INVALID", "final channel shapes differ")
    height, width = shape
    # FITS-backed planes stay on disk; scratch is one tile plus a histogram.
    bytes_per_row = width * 16
    if max_memory_bytes < bytes_per_row:
        raise ProjectE2EError("MEMORY_BUDGET_TOO_SMALL", "one final crop-mask row exceeds memory budget")
    tile_rows = min(height, max(1, max_memory_bytes // bytes_per_row))
    heights = np.zeros(width, dtype=np.int64)
    best: tuple[int, int, int, int, int] | None = None
    common_count = 0
    invalid_counts = dict.fromkeys(channels, 0)
    with ExitStack() as stack:
        planes = {}
        for key, path in channels.items():
            hdul = stack.enter_context(fits.open(path, mode="readonly", memmap=True, checksum=True))
            planes[key] = next(item for item in hdul if item.data is not None and item.data.ndim == 2)
        for y0 in range(0, height, tile_rows):
            y1 = min(height, y0 + tile_rows)
            common = np.ones((y1 - y0, width), dtype=bool)
            for key, plane in planes.items():
                finite = np.isfinite(plane.data[y0:y1])
                invalid_counts[key] += int(finite.size - np.count_nonzero(finite))
                common &= finite
            common_count += int(np.count_nonzero(common))
            for local_y, row in enumerate(common):
                heights = np.where(row, heights + 1, 0)
                candidate = histogram_rectangle(heights, y0 + local_y)
                if candidate is not None and (best is None or candidate > best):
                    best = candidate
    if best is None or best[0] == 0:
        raise ProjectE2EError("FINAL_AUTOCROP_EMPTY", "final channels have no common finite rectangle")
    area, top, left, bottom, right = best
    retained_fraction = area / (height * width)
    if retained_fraction < minimum_retained_fraction:
        raise ProjectE2EError(
            "FINAL_AUTOCROP_TOO_SMALL",
            f"common final crop retains only {retained_fraction:.3%} of the reference frame; "
            f"minimum is {minimum_retained_fraction:.3%}",
        )
    applied = (top, left, bottom, right) != (0, 0, height, width)
    evidence: dict[str, Any] = {
        "mode": "COMMON_FINITE_MAXIMUM_RECTANGLE",
        "applied": applied,
        "inputImageShape": list(shape),
        "outputImageShape": [bottom - top, right - left],
        "bounds": {"top": top, "left": left, "bottom": bottom, "right": right},
        "boundsConvention": "ZERO_BASED_HALF_OPEN_REFERENCE_GRID",
        "retainedPixels": area,
        "retainedFraction": retained_fraction,
        "minimumRetainedFraction": minimum_retained_fraction,
        "commonFinitePixelsBeforeCrop": common_count,
        "commonFiniteFractionBeforeCrop": common_count / (height * width),
        "invalidPixelsBeforeCrop": invalid_counts,
        "invalidPixelsAfterCrop": dict.fromkeys(channels, 0),
        "wcsTransform": {"crpix1Offset": -left, "crpix2Offset": -top},
        "worldCoordinatesPreserved": True,
        "pixelValuesUnchanged": True,
    }
    if not applied:
        return evidence
    points = np.asarray([
        [0, 0], [right - left - 1, 0], [0, bottom - top - 1],
        [right - left - 1, bottom - top - 1],
        [(right - left - 1) / 2, (bottom - top - 1) / 2],
    ], dtype=np.float64)
    for key, path in channels.items():
        header = headers_shapes[key][0].copy()
        original_wcs = WCS(header, naxis=2, relax=False).celestial
        # FITS SIP coefficients are relative to CRPIX. Keeping coefficients
        # unchanged while translating CRPIX also translates the SIP origin.
        header["CRPIX1"] = float(header["CRPIX1"]) - left
        header["CRPIX2"] = float(header["CRPIX2"]) - top
        cropped_wcs = WCS(header, naxis=2, relax=False).celestial
        if not np.allclose(
            original_wcs.all_pix2world(points + [left, top], 0),
            cropped_wcs.all_pix2world(points, 0), rtol=0, atol=1e-10,
        ):
            raise ProjectE2EError("FINAL_AUTOCROP_WCS_INVALID", "cropping changed sky coordinates", path=str(path))
        validation = validate_wcs_header(header, image_shape=(bottom - top, right - left))
        if not validation.valid:
            raise ProjectE2EError("FINAL_AUTOCROP_WCS_INVALID", validation.message, path=str(path))
        header["OAFFCROP"] = ("COMMON", "Final channel common finite-support crop")
        header["OAFFCTOP"] = (top, "Zero-based top before final crop")
        header["OAFFCLEF"] = (left, "Zero-based left before final crop")
        header["OAFFCBOT"] = (bottom, "Exclusive bottom before final crop")
        header["OAFFCRGT"] = (right, "Exclusive right before final crop")
        header["OAFFCRET"] = (retained_fraction, "Retained area fraction of final reference grid")
        header.add_history("Ultra-Fast WBPP: common finite-support crop after final channel alignment; CRPIX translated")
        temporary = path.with_name(f".{path.name}.final-crop")
        try:
            with fits.open(path, mode="readonly", memmap=True, checksum=True) as hdul:
                plane = next(item for item in hdul if item.data is not None and item.data.ndim == 2)
                # Stream the FITS-backed slice; this does not allocate a full
                # additional science frame or alter any retained pixel value.
                fits.writeto(temporary, plane.data[top:bottom, left:right], header, overwrite=False, checksum=True)
            # Leaving the ``with`` block releases the memory map of ``path``
            # (no array of it is retained), which the replace below needs on
            # Windows.
            rename_with_retry(temporary, path, replace=True)
        finally:
            remove_file(temporary)
    return evidence


def _non_finite_as_text(value: Any) -> Any:
    """``value`` with every number that is not finite as text (``"nan"``).

    Canonical JSON rejects such numbers.  A failure receipt holds whatever the
    stages recorded, and a record that cannot be serialised must not keep the
    evidence of a run from being published."""

    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {key: _non_finite_as_text(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_non_finite_as_text(item) for item in value]
    return value


def _cite_staged_receipts(records: Mapping[str, Any], staging: Path) -> None:
    """Give every record that names a receipt of the tree that file's SHA-256.

    Only after ``_sanitize_shareable_tree``: the rewrite changes the bytes of
    a document that held local paths, and a cited digest is the digest of the
    file as it is published."""

    cited = (
        records.get("sharedCalibration"),
        records.get("color"),
        *records.get("subruns", ()),
        *records.get("mosaics", {}).values(),
    )
    for record in cited:
        if isinstance(record, dict) and isinstance(record.get("receipt"), str):
            record["receiptSha256"] = sha256_digest(staging / record["receipt"])


def _failure_result(
    *,
    staging: Path,
    evidence: Path,
    code: str,
    message: str,
    sources: Sequence[Any],
    layout: ProjectLayout,
    records: Mapping[str, Any],
    passed: Sequence[str],
    excluded: Sequence[str],
    finished: bool = False,
) -> ProjectE2EResult:
    """Publish the staging tree as the project's ``.unsolved`` evidence under a failure receipt.

    A receipt staged earlier is withdrawn first: the success receipt of a
    project whose final rename failed (``finished``) says SOLVED, which is
    true only of a published directory.  When the evidence cannot be renamed
    either, the tree stays where it is staged, under a receipt that says so.
    Nothing is deleted, and the result names the directory that holds the
    evidence or, of a finished project, the products."""

    remove_file(staging / "receipt.json")
    _sanitize_shareable_tree(staging, sources)
    _cite_staged_receipts(records, staging)
    source_tokens = {item.path: f"source/{item.source_id}/{Path(item.path).name}" for item in sources}
    public_records = _non_finite_as_text(
        _share_safe_value(dict(records), staging=staging, source_tokens=source_tokens)
    )
    public_layout = _share_safe_value(layout.serializable(), staging=staging, source_tokens=source_tokens)
    # A message may name a file of the tree or a source; the receipt names neither by host path.
    public_message = _share_safe_value(message, staging=staging, source_tokens=source_tokens)

    def write_receipt(evidence_published: bool) -> None:
        receipt_core = {
            "schemaVersion": 1,
            "pipelineVersion": PROJECT_E2E_VERSION,
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "success": False,
            "state": E2EState.UNSOLVED_WORKING.value,
            "code": code,
            "message": public_message,
            "layout": public_layout,
            "sources": [item.serializable() for item in sources],
            "execution": public_records,
            "publication": {
                "successDirectoryPublished": False,
                "evidenceDirectoryPublished": evidence_published,
                "atomic": True,
                "noReplace": True,
            },
        }
        receipt_id = "sha256:" + hashlib.sha256(canonical_json_document(receipt_core)).hexdigest()
        _write_json(staging / "receipt.json", {"receiptId": receipt_id, **receipt_core})

    write_receipt(True)
    kept = evidence
    try:
        _rename_directory_no_replace(staging, evidence)
        _fsync_directory(evidence.parent)
    except E2EError as error:
        kept = staging
        remove_file(staging / "receipt.json")
        write_receipt(False)
        message = f"{message}; the evidence was not published ({_unpublished_reason(error, evidence)}) and stays in {staging}"
    else:
        if finished:
            message = f"{message}; its products are kept in {evidence}"
    return ProjectE2EResult(
        success=False,
        code=code,
        state=E2EState.UNSOLVED_WORKING,
        output_directory=None,
        evidence_directory=str(kept),
        receipt_path=str(kept / "receipt.json"),
        product_paths=(),
        preview_paths=(),
        passed_light_paths=tuple(passed),
        excluded_light_paths=tuple(excluded),
        message=message,
    )


@dataclass(frozen=True, slots=True)
class _ProjectRun:
    """What every stage of one project run shares: the request, the staging
    tree and its records, the admitted and excluded Lights, and progress."""

    request: ProjectE2ERequest
    output: Path
    evidence: Path
    layout: ProjectLayout
    sources: tuple[Any, ...]
    staging: Path
    details: Path
    records: dict[str, Any]
    passed: list[str]
    excluded: list[str]
    project_progress: "_ProjectProgress"


class _SharedMasters(NamedTuple):
    direct_approved_panel: bool
    masters_bias: tuple[str, ...]
    masters_dark: tuple[str, ...]
    masters_flat: tuple[str, ...]
    trusted_generated_master_overrides: tuple[MasterMetadataOverride, ...]


class _AlignedChannels(NamedTuple):
    reference_key: str
    reference_filter: str
    mono_paths: dict[str, Path]
    output_quality: dict[str, dict[str, Any]]
    astrometry_provenance: dict[str, dict[str, Any]]


class _ColorOutputs(NamedTuple):
    mono_previews: dict[Path, str]
    color_result: ColorProductResult | None
    color_paths: dict[str, Path]


def _check_project_request(
    request: ProjectE2ERequest,
    solver_backends: Sequence[SolverBackend],
) -> tuple[Path, Path, ProjectLayout, tuple[Any, ...], Any, dict[str, Any]]:
    """Refuse a request that cannot run before anything is created."""

    output, evidence, layout = _validate_request(request)
    if not solver_backends:
        raise ProjectE2EError("SOLVER_CHAIN_EMPTY", "at least one final-solve backend is required")

    output.parent.mkdir(parents=True, exist_ok=True)
    sources = _all_sources(request.e2e_request)
    if any(Path(item.path) == output or output in Path(item.path).parents for item in sources):
        raise ProjectE2EError("OUTPUT_ALIASES_SOURCE", "output cannot contain or alias a source")
    # Every REVIEW selection must name a Light of exactly one target run; a
    # stale digest from another data set is refused before any work starts.
    run_digests = {
        group.target_key: {sha256_digest(Path(path).resolve(strict=True)) for path in group.light_files}
        for group, _panels in layout.target_runs
    }
    unmatched = sorted(
        digest for digest in {selection["sourceSha256"] for selection in request.review_selections}
        if sum(digest in digests for digests in run_digests.values()) != 1
    )
    if unmatched:
        raise ProjectE2EError(
            "REVIEW_APPROVAL_SOURCE_AMBIGUOUS",
            "review selections must identify exactly one current Light: " + ", ".join(unmatched),
        )
    # Every explicit decision must name a Light of exactly one target run;
    # each run then receives the decisions of its own Lights.
    explicit_selection = request.e2e_request.explicit_selection
    if explicit_selection is not None:
        occurrences = {
            digest: sum(digest in digests for digests in run_digests.values())
            for digest in explicit_selection.by_source
        }
        unknown = sorted(digest for digest, count in occurrences.items() if count == 0)
        if unknown:
            raise ProjectE2EError(
                "SELECTION_SOURCE_UNKNOWN",
                "selection digests name no current Light: " + ", ".join(unknown),
            )
        ambiguous = sorted(digest for digest, count in occurrences.items() if count > 1)
        if ambiguous:
            raise ProjectE2EError(
                "SELECTION_SOURCE_AMBIGUOUS",
                "selection digests name more than one current Light: " + ", ".join(ambiguous),
            )
    return output, evidence, layout, sources, explicit_selection, run_digests


def _prepare_shared_calibration(run: _ProjectRun) -> _SharedMasters:
    """Build the shared calibration library once, or keep a directly approved request as is."""

    request, staging, details, records, project_progress = run.request, run.staging, run.details, run.records, run.project_progress
    project_progress.phase("prepare", 0, 1, "building shared calibration library")
    shared_root = details / "shared-calibration"
    shared_root.mkdir()
    direct_approved_panel = bool(request.e2e_request.review_approvals)
    if direct_approved_panel:
        # The approval digest is bound to the original calibration/source
        # request. Rewriting raw calibration into shared masters would
        # change that context. A one-panel project can safely preserve the
        # exact request and still use run_e2e's within-run master reuse.
        masters_bias = ()
        masters_dark = ()
        masters_flat = ()
        trusted_generated_master_overrides = ()
        shared_receipt = {
            "schemaVersion": 1,
            "stage": "shared-calibration-library",
            "mode": "SINGLE_PANEL_DIRECT_APPROVED_REQUEST",
            "rawIntegrationCount": 0,
        }
        _write_json(shared_root / "receipt.json", shared_receipt)
    else:
        (
            masters_bias,
            masters_dark,
            masters_flat,
            trusted_generated_master_overrides,
            shared_receipt,
        ) = _build_shared_calibration(request.e2e_request, shared_root)
    records["sharedCalibration"] = {
        "receipt": (shared_root / "receipt.json").relative_to(staging).as_posix(),
        "mode": shared_receipt["mode"],
        "rawIntegrationCount": shared_receipt["rawIntegrationCount"],
    }
    project_progress.phase("prepare", 1, 1, "shared calibration library verified")
    return _SharedMasters(direct_approved_panel, masters_bias, masters_dark, masters_flat, trusted_generated_master_overrides)


def _run_target_panels(run: _ProjectRun, shared: _SharedMasters, explicit_selection: Any, run_digests: dict[str, Any], solver_backends: Sequence[SolverBackend], panel_runner: PanelRunner, canvas: Any = None) -> tuple[dict[str, list[tuple[SciencePanel, Path]]], dict[str, dict[str, Any]]] | ProjectE2EResult:
    """Run every target once with all of its filters; a failed target run fails the project.

    With ``canvas`` (a mosaic) every target is a panel that integrates straight
    onto its window of the canvas: each panel run pauses once it has measured
    its reference stars, every panel's solution is then fitted at once on all
    their catalog and overlap stars, and the runs resume to integrate."""

    direct_approved_panel, masters_bias, masters_dark, masters_flat, trusted_generated_master_overrides = shared
    request, evidence, layout, sources, staging, details, records, passed, excluded, project_progress = run.request, run.evidence, run.layout, run.sources, run.staging, run.details, run.records, run.passed, run.excluded, run.project_progress
    panels_by_filter: dict[str, list[tuple[SciencePanel, Path]]] = {}
    panel_quality_by_path: dict[str, dict[str, Any]] = {}
    runs_root = details / RUNS_DIRECTORY
    runs_root.mkdir()
    # Panel runs paused for the joint placement, and what each measured.
    paused: list[tuple[int, SciencePanel, tuple[SciencePanel, ...], PanelStages]] = []
    measured: dict[str, PanelStars] = {}

    def close_paused() -> None:
        """Close every paused run, which removes its own staging; one that
        fails to close does not keep the others open, and its error is raised."""

        failure: Exception | None = None
        while paused:
            try:
                paused.pop()[3].close()
            except Exception as error:
                failure = failure or error
        if failure is not None:
            raise failure

    def finish(index: int, group: SciencePanel, panels: tuple[SciencePanel, ...], sub_result: E2EResult) -> ProjectE2EResult | None:
        passed.extend(sub_result.passed_light_paths)
        excluded.extend(sub_result.excluded_light_paths)
        if not Path(sub_result.receipt_path).is_file():
            # The project receipt cites this file by its digest at publication.
            raise ProjectE2EError(
                "PANEL_RECEIPT_MISSING", "target run reported a receipt that does not exist", path=sub_result.receipt_path
            )
        record = {
            "target": group.target,
            "targetKey": group.target_key,
            "panels": [panel.serializable() for panel in panels],
            "success": sub_result.success,
            "code": sub_result.code,
            "receipt": Path(sub_result.receipt_path).relative_to(staging).as_posix(),
        }
        records["subruns"].append(record)
        try:
            record["screening"] = _screening_record(Path(sub_result.receipt_path), staging, group.target)
        except (OSError, ValueError, json.JSONDecodeError):
            record["screening"] = None
        records["screening"] = _project_screening(records["subruns"])
        if not sub_result.success:
            # The paused runs' staging must be gone before the evidence is published.
            close_paused()
            sub_message = sub_result.message or f"{group.target}/{group.filter_name}: {sub_result.code}"
            _verify_sources(sources)
            return _failure_result(
                staging=staging,
                evidence=evidence,
                code=sub_result.code,
                message=sub_message,
                sources=sources,
                layout=layout,
                records=records,
                passed=passed,
                excluded=excluded,
            )
        products_by_filter = _find_filter_products(
            sub_result, [panel.filter_name for panel in panels]
        )
        record["solvedProducts"] = {}
        for panel in panels:
            product = products_by_filter[panel.filter_name]
            panel_quality_by_path[str(product)] = _accepted_quality(
                Path(sub_result.receipt_path), panel.filter_name
            )
            panels_by_filter.setdefault(panel.filter_key, []).append((panel, product))
            record["solvedProducts"][panel.filter_name] = {
                "path": product.relative_to(staging).as_posix(),
                "sha256": sha256_digest(product),
            }
        project_progress.panel_done(index, group)
        return None

    try:
        # One run per target carries every filter of that target: the run
        # registers all Lights onto one reference frame and crops the filter
        # masters to one common rectangle, so they share their pixel grid.
        for index, (group, panels) in enumerate(layout.target_runs, start=1):
            stages = _start_target_run(
                run, shared, explicit_selection, run_digests, solver_backends, panel_runner, canvas, index, group, runs_root
            )
            try:
                measured[group.target_key] = next(stages)
            except StopIteration as stop:
                failure = finish(index, group, panels, stop.value)
                if failure is not None:
                    return failure
                continue
            paused.append((index, group, panels, stages))
        if measured:
            placements = _solve_placements(measured, max_rms_arcsec=request.e2e_request.max_rms_arcsec)
            records["canvas"]["astrometry"] = next(iter(placements.values()))[1]
        while paused:
            index, group, panels, stages = paused.pop(0)
            try:
                stages.send(placements[group.target_key])
            except StopIteration as stop:
                failure = finish(index, group, panels, stop.value)
            else:
                stages.close()
                raise E2EError("RUN_STAGES_INVALID", "a run pauses only once, to be placed on the mosaic canvas")
            if failure is not None:
                return failure
    except BaseException:
        # The run fails already; a paused run that cannot clean up must not
        # replace that error.
        with suppress(Exception):
            close_paused()
        raise
    return panels_by_filter, panel_quality_by_path


def _start_target_run(
    run: _ProjectRun,
    shared: _SharedMasters,
    explicit_selection: Any,
    run_digests: dict[str, Any],
    solver_backends: Sequence[SolverBackend],
    panel_runner: PanelRunner,
    canvas: Any,
    index: int,
    group: SciencePanel,
    runs_root: Path,
) -> PanelStages:
    """Start one target's run on its own Lights (and the shared masters)."""

    direct_approved_panel, masters_bias, masters_dark, masters_flat, trusted_generated_master_overrides = shared
    request, project_progress = run.request, run.project_progress
    panel_progress = project_progress.panel_callback(index, group)
    panel_progress(ProgressEvent(ProgressStage.INVENTORY, "started",
                                 message=f"target {group.target} ({group.filter_name})"))
    sub_output = runs_root / _safe_token(group.target_key)
    panel_digests = run_digests[group.target_key]
    run_explicit_selection = (
        replace(
            explicit_selection,
            decisions=tuple(
                decision
                for decision in explicit_selection.decisions
                if decision.source_sha256 in panel_digests
            ),
        )
        if explicit_selection is not None
        else None
    )
    mosaic_fields = {"mosaic_canvas": canvas, "mosaic_panel": group.target_key} if canvas is not None else {}
    if direct_approved_panel:
        sub_request = replace(
            request.e2e_request,
            light_files=group.light_files,
            output_directory=str(sub_output),
            **mosaic_fields,
        )
    else:
        panel_pipeline_parameters = replace(
            request.e2e_request.pipeline_parameters,
            raw_frame_metadata_overrides=tuple(
                item
                for item in request.e2e_request.pipeline_parameters.raw_frame_metadata_overrides
                if item.source_sha256 in panel_digests
            ),
            master_metadata_overrides=(
                *request.e2e_request.pipeline_parameters.master_metadata_overrides,
                *trusted_generated_master_overrides,
            ),
        )
        sub_request = replace(
            request.e2e_request,
            light_files=group.light_files,
            flat_files=(),
            dark_files=(),
            bias_files=(),
            master_bias_files=masters_bias,
            master_dark_files=masters_dark,
            master_flat_files=masters_flat,
            output_directory=str(sub_output),
            review_approvals=(),
            pipeline_parameters=panel_pipeline_parameters,
            explicit_selection=run_explicit_selection,
            **mosaic_fields,
        )
        run_selections = [
            selection for selection in request.review_selections
            if selection["sourceSha256"] in panel_digests
        ]
        if run_selections:
            # Bound against this run's own request: its Lights, the
            # shared masters it will use, the gate policy and the
            # pipeline parameters, exactly what run_e2e re-verifies.
            sub_request = bind_review_approval_selections(sub_request, run_selections)
    return panel_runner(sub_request, solver_backends=solver_backends, progress=panel_progress)


def _single_panel_products(run: _ProjectRun, panels_by_filter: dict[str, list[tuple[SciencePanel, Path]]], panel_quality_by_path: dict[str, dict[str, Any]]) -> tuple[dict[str, tuple[str, Path]], dict[str, dict[str, Any]]]:
    """One target: every filter's solved master is its final channel."""

    final_sources: dict[str, tuple[str, Path]] = {}
    final_quality: dict[str, dict[str, Any]] = {}
    for filter_key, panels in sorted(panels_by_filter.items()):
        if len(panels) != 1:
            raise ProjectE2EError(
                "PROJECT_LAYOUT_INVALID", f"filter {filter_key} has {len(panels)} panels outside a mosaic"
            )
        panel, path = panels[0]
        final_sources[filter_key] = (panel.filter_name, path)
        final_quality[filter_key] = panel_quality_by_path[str(path)]
        run.records["mosaics"][filter_key] = {"mode": "SINGLE_SOLVED_PANEL", "panelCount": 1}
    return final_sources, final_quality


def _plan_canvas_stage(run: _ProjectRun, solver_backends: Sequence[SolverBackend]) -> Any:
    """Plan the mosaic canvas from one solved Light of every panel."""

    project_progress = run.project_progress
    project_progress.phase("mosaic", 0, 1, "solving one Light of every panel to plan the mosaic canvas")
    try:
        plan, record = _plan_mosaic_canvas(
            [(group.target_key, group.light_files) for group, _ in run.layout.target_runs],
            run.request.e2e_request,
            solver_backends,
            run.details,
        )
    except MosaicStageError as error:
        if error.survey is not None:
            run.records["canvas"] = {"schemaVersion": 1, "survey": error.survey}
        _verify_sources(run.sources)
        return _failure_result(
            staging=run.staging,
            evidence=run.evidence,
            code=error.code,
            message=str(error),
            sources=run.sources,
            layout=run.layout,
            records=run.records,
            passed=run.passed,
            excluded=run.excluded,
        )
    run.records["canvas"] = record
    return plan


def _canvas_mosaic_stage(
    run: _ProjectRun,
    panels_by_filter: dict[str, list[tuple[SciencePanel, Path]]],
    plan: Any,
    verifier: Any,
) -> tuple[dict[str, tuple[str, Path]], dict[str, dict[str, Any]]] | ProjectE2EResult:
    """Every filter's mosaic on the shared canvas, its WCS verified on catalog stars."""

    request, records, project_progress = run.request, run.records, run.project_progress
    # Drizzled panels lie on the canvas this many times finer.
    scale = (
        int(request.e2e_request.drizzle.scale)
        if request.e2e_request.integration_mode is IntegrationMode.DRIZZLE
        else 1
    )
    try:
        panels = {
            filter_key: (
                items[0][0].filter_name,
                [
                    _panel_product(panel.target_key, panel.filter_name, path, _safe_token(panel.filter_name), scale)
                    for panel, path in items
                ],
            )
            for filter_key, items in panels_by_filter.items()
        }
        mosaic_root = run.details / "mosaics"
        mosaic_root.mkdir()
        paths, qualities, receipts, summary = _assemble_canvas_mosaics(
            plan,
            panels,
            mosaic_root,
            verifier=verifier,
            minimum_matches=request.e2e_request.min_matches,
            maximum_rms_arcsec=request.e2e_request.max_rms_arcsec,
            scale=scale,
            progress=lambda current, total, message: project_progress.phase("mosaic", current, total, message),
        )
    except (MosaicGateError, MosaicStageError) as error:
        records["mosaics"]["failure"] = {"code": error.code, **getattr(error, "receipt", {})}
        _verify_sources(run.sources)
        return _failure_result(
            staging=run.staging,
            evidence=run.evidence,
            code=error.code,
            message=str(error),
            sources=run.sources,
            layout=run.layout,
            records=records,
            passed=run.passed,
            excluded=run.excluded,
        )
    records["mosaics"]["canvas"] = summary
    final_sources: dict[str, tuple[str, Path]] = {}
    final_quality: dict[str, dict[str, Any]] = {}
    for filter_key, path in paths.items():
        receipt = receipts[filter_key]
        receipt_path = path.parent / "receipt.json"
        _write_json(receipt_path, receipt)
        records["mosaics"][filter_key] = {
            "mode": "CANVAS_MOSAIC",
            "panelCount": len(panels_by_filter[filter_key]),
            "verdict": receipt["verdict"],
            "gates": receipt["gates"],
            "receipt": receipt_path.relative_to(run.staging).as_posix(),
        }
        quality = qualities[filter_key]
        if quality is None or quality.get("catalogManaged") is not True:
            _verify_sources(run.sources)
            return _failure_result(
                staging=run.staging,
                evidence=run.evidence,
                code="MOSAIC_ASTROMETRY_EVIDENCE_MISSING",
                message=f"{receipt['filter']} mosaic lacks managed catalog verification of its canvas WCS",
                sources=run.sources,
                layout=run.layout,
                records=records,
                passed=run.passed,
                excluded=run.excluded,
            )
        final_sources[filter_key] = (panels_by_filter[filter_key][0][0].filter_name, path)
        final_quality[filter_key] = dict(quality)
    return final_sources, final_quality


def _canvas_channels(run: _ProjectRun, final_sources: dict[str, tuple[str, Path]], final_quality: dict[str, dict[str, Any]]) -> _AlignedChannels:
    """Mosaics of one canvas share every pixel: publish them as they are."""

    staging, records, project_progress = run.staging, run.records, run.project_progress
    reference_key = next((key for key in ("l", "r", "g", "b") if key in final_sources), sorted(final_sources)[0])
    reference_filter = final_sources[reference_key][0]
    mono_paths: dict[str, Path] = {}
    astrometry_provenance: dict[str, dict[str, Any]] = {}
    project_progress.phase("alignment", 0, len(final_sources), "mosaics share the canvas grid")
    for key, (filter_name, source) in sorted(final_sources.items()):
        destination = staging / f"{_safe_token(filter_name)}.fits"
        publication = _publish_file(source, destination)
        provenance = {
            "type": "CANVAS_CATALOG_VERIFIED",
            "freshSolveOnThisPixelGrid": False,
            "catalogVerifiedOnThisPixelGrid": True,
            "sourceSolution": _astrometry_gui_evidence(source, final_quality[key]),
            "qualityAppliesTo": "CANVAS_WCS_VERIFIED_ON_THIS_GRID",
        }
        records["alignment"][key] = {
            "filter": filter_name,
            "mode": "CANVAS_GRID",
            "referenceFilter": reference_filter,
            "wcsProvenance": "CANVAS_CATALOG_VERIFIED",
            "publication": publication,
            "coverageFraction": 1.0,
            "source": _source_identity(source),
            "output": _source_identity(destination),
            "astrometryProvenance": provenance,
        }
        astrometry_provenance[key] = provenance
        mono_paths[key] = destination
        project_progress.phase("alignment", len(mono_paths), len(final_sources), f"{filter_name}: on the canvas grid")
    records["finalCrop"] = {"mode": "CANVAS_UNCROPPED", "applied": False}
    return _AlignedChannels(reference_key, reference_filter, mono_paths, dict(final_quality), astrometry_provenance)


def _align_channels(run: _ProjectRun, final_sources: dict[str, tuple[str, Path]], final_quality: dict[str, dict[str, Any]], reproject_provider: ReprojectProvider | None) -> _AlignedChannels:
    """Put every solved channel on the reference grid and crop them to one rectangle."""

    request, staging, records, project_progress = run.request, run.staging, run.records, run.project_progress
    # Luminance carries the detail of an LRGB product, so when channels do
    # not already share their grid it is the one that stays unresampled.
    reference_key = next(
        (key for key in ("l", "r", "g", "b") if key in final_sources),
        sorted(final_sources)[0],
    )
    reference_filter, reference_path = final_sources[reference_key]
    mono_paths: dict[str, Path] = {}
    output_quality: dict[str, dict[str, Any]] = {}
    astrometry_provenance: dict[str, dict[str, Any]] = {}
    project_progress.phase("alignment", 0, len(final_sources), "aligning solved channels onto the reference grid")
    for key, (filter_name, source) in sorted(final_sources.items()):
        # ``<FILTER>.fits`` so PixInsight labels the opened image with the
        # channel name (its view identifier comes from the file name).
        destination = staging / f"{_safe_token(filter_name)}.fits"
        if key == reference_key:
            publication = _publish_file(source, destination)
            alignment = {
                "filter": filter_name,
                "mode": "REFERENCE_SOLVED_GRID",
                "referenceFilter": reference_filter,
                "wcsProvenance": "INDEPENDENT_SOLVE",
                "publication": publication,
                "coverageFraction": 1.0,
                "source": _source_identity(source),
                "output": _source_identity(destination),
            }
        else:
            alignment = _align_channel(
                source,
                reference_path,
                destination,
                filter_name=filter_name,
                reference_filter=reference_filter,
                provider=reproject_provider,
                tolerance_pixels=request.channel_wcs_tolerance_pixels,
                minimum_coverage=request.minimum_channel_alignment_coverage,
            )
        source_header = fits.getheader(source)
        source_solution = _astrometry_gui_evidence(source, final_quality[key])
        reference_solution = _astrometry_gui_evidence(
            reference_path, final_quality[reference_key]
        )
        if alignment["mode"] == "REPROJECTED_INDEPENDENT_SOLVE":
            output_quality[key] = final_quality[reference_key]
            provenance = {
                "type": "PROPAGATED_VERIFIED",
                "freshSolveOnThisPixelGrid": False,
                "referenceFilter": reference_filter,
                "referenceSolution": reference_solution,
                "sourceSolution": source_solution,
                "reprojection": {
                    "backendId": alignment["backendId"],
                    "backendVersion": alignment["backendVersion"],
                    "coverageFraction": alignment["coverageFraction"],
                    "sampleCount": alignment["sampleCount"],
                    "maximumNinePointResidualPixelsBeforeAlignment": alignment[
                        "maximumNinePointResidualPixelsBeforeAlignment"
                    ],
                    "maximumNinePointResidualPixelsAfterAlignment": alignment[
                        "maximumNinePointResidualPixelsAfterAlignment"
                    ],
                },
                "qualityAppliesTo": "REFERENCE_SOLVED_WCS_PROPAGATED_TO_VERIFIED_GRID",
            }
        elif source_header.get("OAFWCSPR") == "INHERITED_SAME_GRID":
            # Its own solve missed a gate: the solve is its grid's, and the
            # catalog refit verified it on this master's own pixels.
            alignment["wcsProvenance"] = "INHERITED_SAME_GRID"
            output_quality[key] = final_quality[key]
            provenance = {
                "type": "SAME_GRID_CATALOG_VERIFIED",
                "freshSolveOnThisPixelGrid": False,
                "sameGridSolveInherited": source_header["OAFWCSSG"],
                "sourceSolution": source_solution,
                "qualityAppliesTo": "INHERITED_WCS_VERIFIED_ON_THIS_GRID",
            }
        else:
            output_quality[key] = final_quality[key]
            provenance = {
                "type": "FRESH_SOLVE_UNCHANGED_GRID",
                "freshSolveOnThisPixelGrid": True,
                "sourceSolution": source_solution,
                "qualityAppliesTo": "SOURCE_SOLVED_WCS_UNCHANGED",
            }
        alignment["astrometryProvenance"] = provenance
        astrometry_provenance[key] = provenance
        mono_paths[key] = destination
        records["alignment"][key] = alignment
        project_progress.phase("alignment", len(mono_paths), len(final_sources), f"{filter_name}: channel alignment verified")

    if request.e2e_request.pipeline_parameters.auto_crop:
        final_crop = _crop_final_channels(
            mono_paths,
            minimum_retained_fraction=request.e2e_request.pipeline_parameters.minimum_crop_fraction,
            max_memory_bytes=request.e2e_request.pipeline_parameters.registration_memory_bytes,
        )
        records["finalCrop"] = final_crop
        for key, path in mono_paths.items():
            # Final identities must describe the cropped files consumed by
            # previews, RGB and GUI verification, not the intermediate grid.
            records["alignment"][key]["output"] = _source_identity(path)
            if final_crop["applied"]:
                # The crop rewrote the file, so it no longer shares the
                # run master's storage.
                records["alignment"][key]["publication"] = "CROPPED_COPY"
                provenance = astrometry_provenance[key]
                provenance["type"] = "PROPAGATED_VERIFIED"
                provenance["freshSolveOnThisPixelGrid"] = False
                provenance["finalCrop"] = final_crop
                provenance["qualityAppliesTo"] = "SOLVED_WCS_TRANSLATED_TO_COMMON_CROPPED_GRID"
    else:
        records["finalCrop"] = {"mode": "DISABLED", "applied": False}
    return _AlignedChannels(reference_key, reference_filter, mono_paths, output_quality, astrometry_provenance)


def _super_luminance_stage(run: _ProjectRun, final_sources: dict[str, tuple[str, Path]], aligned: _AlignedChannels) -> Path | None:
    """The super luminance of the published broadband channels, beside them
    as ``SuperL.fits``, when the recipe keeps it on and at least two of them
    qualify."""

    if not run.request.e2e_request.super_luminance:
        run.records["superLuminance"] = {"algorithm": SUPER_LUMINANCE_ALGORITHM, "status": "DISABLED"}
        return None
    run.project_progress.phase("color", 0, 1, "combining the broadband channels into the super luminance")
    destination = run.staging / f"{SUPER_LUMINANCE_FILTER}.fits"
    started = time.perf_counter()
    record = build_super_luminance(
        aligned.mono_paths,
        aligned.reference_key,
        destination,
        filter_names={key: name for key, (name, _path) in final_sources.items()},
    )
    record["seconds"] = round(time.perf_counter() - started, 3)
    if record["status"] == "CREATED":
        record["output"] = _source_identity(destination)
    run.records["superLuminance"] = record
    return destination if record["status"] == "CREATED" else None


def _stable_products(
    run: _ProjectRun,
    final_sources: dict[str, tuple[str, Path]],
    final_quality: dict[str, dict[str, Any]],
    aligned: _AlignedChannels,
    provider: ReprojectProvider | None,
) -> dict[str, tuple[Path, Path, str]]:
    """Publish a separately verified Stable set on the ordinary project grid."""
    options = run.request.e2e_request.pipeline_parameters.proper_coaddition
    if not options.enabled or options.mode != "stable":
        return {}
    subruns = run.records["subruns"]
    if len(subruns) != 1:
        raise ProjectE2EError("STABLE_GRID_INVALID", "Stable requires a single target")
    receipt = run.staging / subruns[0]["receipt"]
    panel = json.loads(receipt.read_text(encoding="utf-8"))
    group = panel.get("integration", {}).get("properCoaddition", {})
    if group.get("status") != "PUBLISHED" or group.get("algorithm") != options.algorithm_id:
        raise ProjectE2EError("STABLE_MISSING", "target did not publish the requested Stable coadd")
    filters = group.get("filters")
    if not isinstance(filters, dict):
        raise ProjectE2EError("STABLE_MISSING", "target receipt is missing Stable channel identities")
    sources: dict[str, tuple[str, Path]] = {}
    for key, (name, master) in final_sources.items():
        path = master.parent / f"{_safe_token(name)}.{options.suffix}.fits"
        item = filters.get(name, {})
        if (
            not isinstance(item, dict)
            or item.get("output") != path.relative_to(receipt.parent).as_posix()
            or item.get("wcsSource") != master.relative_to(receipt.parent).as_posix()
            or not path.is_file()
            or item.get("sha256") != sha256_digest(path)
        ):
            raise ProjectE2EError("STABLE_IDENTITY_MISMATCH", f"Stable product for {name} failed verification")
        sources[key] = (name, path)

    directory = run.staging / "Stable"
    directory.mkdir()
    records: dict[str, Any] = {"algorithm": options.algorithm_id, "alignment": {}, "primaryProduct": False}
    run.records["stable"] = records
    secondary = replace(run, staging=directory, records=records)
    channels = _align_channels(secondary, sources, final_quality, provider)
    for entry in records["alignment"].values():
        if entry["mode"] != "REPROJECTED_INDEPENDENT_SOLVE":
            entry["wcsProvenance"] = "INHERITED_SAME_GRID"
        entry["astrometryProvenance"] = {
            "type": "PROPAGATED_VERIFIED",
            "freshSolveOnThisPixelGrid": False,
            "qualityAppliesTo": "ORDINARY_MASTER_WCS_INHERITED_BY_STABLE",
        }
    additional = dict(channels.mono_paths)
    references = {key: key for key in additional}
    luminance = _super_luminance_stage(secondary, sources, channels)
    if luminance is not None:
        additional["superL"] = luminance
        references["superL"] = aligned.reference_key
    previews = directory / "previews"
    previews.mkdir()
    products: dict[str, tuple[Path, Path, str]] = {}
    for key, path in additional.items():
        ref = references[key]
        error, ref_shape, shape = _five_point_pixel_error(aligned.mono_paths[ref], path)
        if ref_shape != shape or not math.isfinite(error) or error > 1e-6:
            raise ProjectE2EError("STABLE_GRID_INVALID", f"{path.name} differs from its verified project grid")
        preview = previews / f"{path.stem}.png"
        args = run.request.e2e_request.pipeline_parameters
        render_auto_stretch_preview(path, preview, max_long_edge=args.preview_max_long_edge,
                                     max_memory_bytes=args.registration_memory_bytes)
        name = SUPER_LUMINANCE_FILTER if key == "superL" else sources[key][0]
        products[name] = (path, preview, ref)
    return products


def _render_previews_and_color(run: _ProjectRun, final_sources: dict[str, tuple[str, Path]], aligned: _AlignedChannels, color_builder: ColorBuilder, super_luminance: Path | None) -> _ColorOutputs:
    """Render the mono previews and, with R, G and B present, the colour
    products, whose luminance is L or, when the recipe asks and one was
    built, the super luminance."""

    reference_key, reference_filter, mono_paths, output_quality, astrometry_provenance = aligned
    request, staging, details, records, project_progress = run.request, run.staging, run.details, run.records, run.project_progress
    preview_root = staging / "previews"
    preview_root.mkdir()
    mono_previews: dict[Path, str] = {}
    previewed = [(final_sources[key][0], path) for key, path in sorted(mono_paths.items())]
    if super_luminance is not None:
        previewed.append((SUPER_LUMINANCE_FILTER, super_luminance))
    color_total = len(previewed) + int({"r", "g", "b"}.issubset(mono_paths))
    project_progress.phase("color", 0, color_total, "rendering mono previews and color products")
    for name, path in previewed:
        preview = preview_root / f"{path.stem}.png"
        render_auto_stretch_preview(
            path,
            preview,
            max_long_edge=request.e2e_request.pipeline_parameters.preview_max_long_edge,
            max_memory_bytes=request.e2e_request.pipeline_parameters.registration_memory_bytes,
        )
        mono_previews[preview] = name
        project_progress.phase("color", len(mono_previews), color_total, f"{name}: preview rendered")

    color_result: ColorProductResult | None = None
    color_paths: dict[str, Path] = {}
    if {"r", "g", "b"}.issubset(mono_paths):
        luminance = mono_paths.get("l")
        if request.e2e_request.color_luminance == "superL" and super_luminance is not None:
            luminance = super_luminance
        color_result = color_builder(
            ColorProductRequest(
                red_path=str(mono_paths["r"]),
                green_path=str(mono_paths["g"]),
                blue_path=str(mono_paths["b"]),
                luminance_path=str(luminance) if luminance is not None else None,
                output_directory=str(details / "color"),
                wcs_tolerance_pixels=request.channel_wcs_tolerance_pixels,
                preview_max_long_edge=request.e2e_request.pipeline_parameters.preview_max_long_edge,
                artifact_root=str(staging),
            )
        )
        # The color stage publishes into ``details/color``; its FITS and
        # previews surface at the top level like the mono channels.
        color_publication = {}
        for name, source in (
            ("linearRgb", Path(color_result.linear_rgb_path)),
            ("previewTiff", Path(color_result.preview_tiff_path)),
            ("previewPng", Path(color_result.preview_png_path)),
        ):
            final = (staging if name == "linearRgb" else preview_root) / source.name
            color_publication[name] = _publish_file(source, final)
            color_paths[name] = final
        records["color"] = {
            "status": "SOLVED_LRGB" if luminance is not None else "SOLVED_RGB",
            "receipt": Path(color_result.receipt_path).relative_to(staging).as_posix(),
            "publication": color_publication,
            "luminanceParticipated": luminance is not None,
            "luminanceRequested": request.e2e_request.color_luminance,
            "luminanceSource": (
                None if luminance is None else SUPER_LUMINANCE_FILTER if luminance == super_luminance else final_sources["l"][0]
            ),
            "astrometryProvenance": {
                "type": "PROPAGATED_VERIFIED",
                "freshSolveOnRgbCube": False,
                "referenceFilter": reference_filter,
                "referenceSolution": _astrometry_gui_evidence(
                    mono_paths[reference_key], output_quality[reference_key]
                ),
                "channelGeometryVerified": True,
                "finalCrop": records["finalCrop"],
                "channelProvenanceTypes": {
                    key: astrometry_provenance[key]["type"]
                    for key in sorted(mono_paths)
                },
                "qualityAppliesTo": "REFERENCE_SOLVED_WCS_PROPAGATED_TO_RGB_GRID",
            },
        }
    else:
        records["color"] = {
            "status": "NOT_CREATED_MISSING_RGB_CHANNELS",
            "availableFilters": sorted(final_sources),
            "missingRequiredChannels": sorted({"r", "g", "b"} - set(mono_paths)),
            "monoProductsPublished": True,
        }

    project_progress.phase("color", color_total, color_total, "color and preview products created")
    return _ColorOutputs(mono_previews, color_result, color_paths)


def _verify_and_publish(run: _ProjectRun, panels_by_filter: dict[str, list[tuple[SciencePanel, Path]]], final_sources: dict[str, tuple[str, Path]], aligned: _AlignedChannels, color: _ColorOutputs, super_luminance: Path | None, stable: dict[str, tuple[Path, Path, str]]) -> ProjectE2EResult:
    """Verify sources and products, write the receipt and publish the project atomically."""

    mono_previews, color_result, color_paths = color
    preview_paths = list(mono_previews)
    luminance_participated = color_result is not None and run.records["color"]["luminanceParticipated"]
    reference_key, reference_filter, mono_paths, output_quality, astrometry_provenance = aligned
    request, output, layout, sources, staging, records, passed, excluded, project_progress = run.request, run.output, run.layout, run.sources, run.staging, run.records, run.passed, run.excluded, run.project_progress
    project_progress.phase("verify", 0, 1, "verifying source identities, final products, and receipts")
    _verify_sources(sources)
    _sanitize_shareable_tree(staging, sources)
    _cite_staged_receipts(records, staging)
    public_records = _share_safe_value(
        records,
        staging=staging,
        source_tokens={
            item.path: f"source/{item.source_id}/{Path(item.path).name}"
            for item in sources
        },
    )
    public_layout = _share_safe_value(
        layout.serializable(),
        staging=staging,
        source_tokens={
            item.path: f"source/{item.source_id}/{Path(item.path).name}"
            for item in sources
        },
    )
    final_artifacts = []
    final_digests = _sha256_many(
        [
            *(path for _key, path in sorted(mono_paths.items())),
            *((super_luminance,) if super_luminance is not None else ()),
            *(
                (color_paths["linearRgb"], color_paths["previewTiff"], color_paths["previewPng"])
                if color_result is not None
                else ()
            ),
            *preview_paths,
            *(p for master, preview, _ in stable.values() for p in (master, preview)),
        ]
    )
    for key, path in sorted(mono_paths.items()):
        artifact = _artifact(path, staging, "SOLVED_MONO_FITS", digests=final_digests)
        artifact["filter"] = final_sources[key][0]
        artifact["astrometry"] = _astrometry_gui_evidence(
            path, output_quality[key]
        )
        artifact["astrometryProvenance"] = astrometry_provenance[key]
        artifact["finalGate"] = {
            "status": "PASS",
            "managedCatalogRequired": True,
            "freshMosaicSolve": False,
            "canvasCatalogVerified": astrometry_provenance[key]["type"] == "CANVAS_CATALOG_VERIFIED",
            "channelAlignmentPassed": True,
            "freshSolveOnThisPixelGrid": astrometry_provenance[key][
                "freshSolveOnThisPixelGrid"
            ],
            "propagatedReferenceWcsVerified": astrometry_provenance[key]["type"]
            == "PROPAGATED_VERIFIED",
        }
        final_artifacts.append(artifact)
    product_paths = list(mono_paths.values())
    if super_luminance is not None:
        # The broadband channels combined on the reference's grid keep the
        # reference's WCS, verified there.
        artifact = _artifact(super_luminance, staging, "SOLVED_MONO_FITS", digests=final_digests)
        artifact["filter"] = SUPER_LUMINANCE_FILTER
        artifact["astrometry"] = _astrometry_gui_evidence(super_luminance, output_quality[reference_key])
        artifact["astrometryProvenance"] = {
            "type": "PROPAGATED_VERIFIED",
            "freshSolveOnThisPixelGrid": False,
            "referenceFilter": reference_filter,
            "referenceSolution": _astrometry_gui_evidence(mono_paths[reference_key], output_quality[reference_key]),
            "qualityAppliesTo": "REFERENCE_SOLVED_WCS_PROPAGATED_TO_SUPER_LUMINANCE",
        }
        artifact["finalGate"] = {
            "status": "PASS",
            "managedCatalogRequired": True,
            "freshSolveOnThisPixelGrid": False,
            "propagatedReferenceWcsVerified": True,
        }
        final_artifacts.append(artifact)
        product_paths.append(super_luminance)
    if color_result is not None:
        for path, kind in (
            (color_paths["linearRgb"], "LINEAR_RGB_FITS"),
            (color_paths["previewTiff"], "RGB_PREVIEW_TIFF_16"),
            (color_paths["previewPng"], "RGB_PREVIEW_PNG_16"),
        ):
            final_artifacts.append(_artifact(path, staging, kind, digests=final_digests))
            product_paths.append(path)
        rgb_artifact = next(
            item for item in final_artifacts if item["kind"] == "LINEAR_RGB_FITS"
        )
        rgb_artifact["astrometry"] = _astrometry_gui_evidence(
            color_paths["linearRgb"], output_quality[reference_key]
        )
        rgb_artifact["astrometryProvenance"] = records["color"][
            "astrometryProvenance"
        ]
        rgb_artifact["wcsProvenance"] = "PROPAGATED_VERIFIED"
        rgb_artifact["finalGate"] = {
            "status": "PASS",
            "rgbChannelsPresent": True,
            "luminanceParticipated": luminance_participated,
            "strictGeometryAndWcsAlignment": True,
            "freshSolveOnRgbCube": False,
            "propagatedReferenceWcsVerified": True,
        }
    for path, name in mono_previews.items():
        preview_artifact = _artifact(path, staging, "MONO_PREVIEW_PNG", digests=final_digests)
        if stable:
            # The desktop pairs both sets of previews by channel and variant.
            preview_artifact["filter"] = name
        final_artifacts.append(preview_artifact)

    for name, (path, preview, ref) in stable.items():
        artifact = _artifact(path, staging, "SOLVED_MONO_FITS", digests=final_digests)
        artifact.update(filter=name, variant="stable", primaryProduct=False)
        artifact["astrometry"] = _astrometry_gui_evidence(path, output_quality[ref])
        artifact["astrometryProvenance"] = {
            "type": "PROPAGATED_VERIFIED", "freshSolveOnThisPixelGrid": False,
            "referenceFilter": final_sources[ref][0],
            "qualityAppliesTo": "ORDINARY_MASTER_WCS_INHERITED_BY_STABLE",
        }
        artifact["finalGate"] = {
            "status": "PASS", "managedCatalogRequired": True,
            "freshSolveOnThisPixelGrid": False, "propagatedReferenceWcsVerified": True,
        }
        final_artifacts.append(artifact)
        preview_artifact = _artifact(preview, staging, "MONO_PREVIEW_PNG", digests=final_digests)
        preview_artifact.update(filter=name, variant="stable", primaryProduct=False)
        final_artifacts.append(preview_artifact)
        product_paths.append(path)
        preview_paths.append(preview)
    if request.e2e_request.comet is not None:
        comet.publish_derivatives(staging, records, final_artifacts, product_paths, preview_paths, _artifact)
    code = "PROJECT_COLOR_SUCCEEDED" if color_result is not None else "PROJECT_MONO_SUCCEEDED"
    receipt_core = {
        "schemaVersion": 1,
        "pipelineVersion": PROJECT_E2E_VERSION,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "success": True,
        "state": E2EState.SOLVED.value,
        "code": code,
        "recipeDigest": request.e2e_request.recipe_digest,
        "calibrationPolicy": workflow_receipt(request.e2e_request.pipeline_parameters.calibration_workflow),
        "layout": public_layout,
        "sources": [item.serializable() for item in sources],
        "execution": public_records,
        "finalProducts": {
            "monoFilters": [final_sources[key][0] for key in sorted(final_sources)],
            "rgbCreated": color_result is not None,
            "superLuminance": super_luminance is not None,
            "luminanceParticipated": luminance_participated,
            "artifacts": final_artifacts,
            "guiArtifacts": final_artifacts,
            "resultGate": {
                "status": "PASS",
                "allMonoProductsSolved": True,
                "managedCatalogEvidenceRequired": True,
                "sourceIdentityVerifiedAtCommit": True,
                "mosaicCoverageOverlapSeamPassed": True,
                "propagatedAlignedChannelsVerified": all(
                    value["type"]
                    in {
                        "FRESH_SOLVE_UNCHANGED_GRID",
                        "SAME_GRID_CATALOG_VERIFIED",
                        "PROPAGATED_VERIFIED",
                        "CANVAS_CATALOG_VERIFIED",
                    }
                    for value in astrometry_provenance.values()
                ),
                "rgbState": (
                    "SOLVED_LRGB"
                    if luminance_participated
                    else "SOLVED_RGB"
                    if color_result is not None
                    else "MONO_ONLY_CHANNELS_MISSING"
                ),
            },
        },
        "publication": {
            "atomic": True,
            "noReplace": True,
            "outerTransaction": True,
            "sourceMutation": False,
            "failurePublishesUnsolvedEvidenceOnly": True,
        },
    }
    receipt_id = "sha256:" + hashlib.sha256(canonical_json_document(receipt_core)).hexdigest()
    _write_json(staging / "receipt.json", {"receiptId": receipt_id, **receipt_core})
    project_progress.phase("verify", 1, 1, "final products and receipt verified")
    project_progress.phase("publish", 0, 1, "atomically publishing the complete project")
    _fsync_directory(staging)
    try:
        _rename_directory_no_replace(staging, output)
    except E2EError as error:
        # The project is complete and verified; only its last rename failed.
        unpublished = f"the finished project was not published: {_unpublished_reason(error, output)}"
        try:
            return _failure_result(
                staging=staging, evidence=run.evidence, code=error.code, message=unpublished,
                sources=sources, layout=layout, records=records, passed=passed, excluded=excluded, finished=True,
            )
        except Exception as evidence_error:
            return ProjectE2EResult(
                success=False, code=error.code, state=E2EState.UNSOLVED_WORKING,
                output_directory=None, evidence_directory=str(staging),
                receipt_path=str(staging / "receipt.json"), product_paths=(), preview_paths=(),
                passed_light_paths=tuple(passed), excluded_light_paths=tuple(excluded),
                message=(
                    f"{unpublished}; its failure receipt could not be written "
                    f"({type(evidence_error).__name__}: {evidence_error}); its products stay in the staging "
                    f"directory {staging}, which is not a published result"
                ),
            )
    _fsync_directory(output.parent)
    # Progress cannot turn an already committed success into a failure.
    # The desktop's independent artifact verification releases the final 1%.
    try:
        project_progress.phase("publish", 1, 1, "project published; desktop verification pending")
    except Exception:
        pass
    return ProjectE2EResult(
        success=True,
        code=code,
        state=E2EState.SOLVED,
        output_directory=str(output),
        evidence_directory=None,
        receipt_path=str(output / "receipt.json"),
        product_paths=tuple(str(output / path.relative_to(staging)) for path in product_paths),
        preview_paths=tuple(str(output / path.relative_to(staging)) for path in preview_paths),
        passed_light_paths=tuple(passed),
        excluded_light_paths=tuple(excluded),
        mono_filters=tuple(final_sources[key][0] for key in sorted(final_sources)),
        color_product_path=(
            str(output / color_paths["linearRgb"].relative_to(staging))
            if color_result is not None
            else None
        ),
    )


def run_project_e2e(
    request: ProjectE2ERequest,
    *,
    solver_backends: Sequence[SolverBackend],
    progress: ProgressCallback | None = None,
    reproject_provider: ReprojectProvider | None = None,
    panel_runner: PanelRunner = run_e2e_stages,
    color_builder: ColorBuilder = build_color_product,
) -> ProjectE2EResult:
    """Run each opted-in comet session in a separate stellar reference frame."""

    def run_single(item, callback):
        return _run_single_project(
            item, solver_backends=solver_backends, progress=callback,
            reproject_provider=reproject_provider, panel_runner=panel_runner,
            color_builder=color_builder,
        )

    if request.e2e_request.comet is not None:
        return _run_comet_sessions(request, run_single, progress)
    return run_single(request, progress)


def _run_comet_sessions(request, run_single, progress):
    """Publish only after every session passed the normal stellar checks."""
    base = request.e2e_request
    output, evidence, layout = _validate_request(request)
    sources = _all_sources(base)
    groups = comet.group_sessions(request, sources)
    if len(groups) == 1:
        return run_single(request, progress)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.", suffix=PROJECT_STAGING_SUFFIX, dir=output.parent)
    )
    records = {"subruns": []}
    screenings = []
    passed, excluded, artifacts, products, previews, gates = [], [], [], [], [], []
    try:
        for i, (paths, opts) in enumerate(groups):
            name = f"Session-{i + 1:02}"
            folder = staging / name
            inv = replace(
                request.inventory,
                assets=tuple(
                    a for a in request.inventory.assets if a.role != AssetRole.LIGHT or a.path in paths
                ),
            )
            sub = replace(base, light_files=tuple(sorted(paths)), comet=opts, output_directory=str(folder))
            child = replace(request, e2e_request=sub, inventory=inv, output_directory=str(folder))

            def notify(event, i=i):
                if progress and isinstance(event, ProjectProgressEvent):
                    progress(
                        replace(
                            event,
                            overall_fraction=(i + event.overall_fraction) / len(groups),
                            message=f"[{i + 1}/{len(groups)}] {event.message}",
                        )
                    )

            result = run_single(child, notify)
            passed.extend(result.passed_light_paths)
            excluded.extend(result.excluded_light_paths)
            if not result.success:
                raise E2EError(result.code, result.message or f"{name} failed")
            comet.collect_session(folder, records, gates, screenings, artifacts)
            products.extend(str(output / Path(p).relative_to(staging)) for p in result.product_paths)
            previews.extend(str(output / Path(p).relative_to(staging)) for p in result.preview_paths)
        records["screening"] = _project_screening(screenings)
        _verify_sources(sources)
        required = (
            "allMonoProductsSolved",
            "managedCatalogEvidenceRequired",
            "sourceIdentityVerifiedAtCommit",
            "mosaicCoverageOverlapSeamPassed",
        )
        if any(g["status"] != "PASS" or not all(g[k] is True for k in required) for g in gates):
            raise E2EError("COMET_SESSION_GATE", "A stellar result did not pass its publication gate")
        core = dict(
            schemaVersion=1,
            pipelineVersion="comet-sessions-v1",
            createdAt=datetime.now(timezone.utc).isoformat(),
            success=True,
            state="SOLVED",
            code="COMET_SESSIONS_SUCCEEDED",
            recipeDigest=base.recipe_digest,
            execution=records,
            sources=[s.serializable() for s in sources],
            finalProducts=dict(
                guiArtifacts=artifacts,
                artifacts=artifacts,
                resultGate={"status": "PASS", "scope": "STELLAR_MASTERS", **{k: True for k in required}},
            ),
            publication=dict(atomic=True, noReplace=True, sourceMutation=False),
        )
        _write_json(
            staging / "receipt.json",
            {"receiptId": "sha256:" + hashlib.sha256(canonical_json_document(core)).hexdigest(), **core},
        )
        _fsync_directory(staging)
        _rename_directory_no_replace(staging, output)
        return ProjectE2EResult(
            True,
            core["code"],
            E2EState.SOLVED,
            str(output),
            None,
            str(output / "receipt.json"),
            tuple(products),
            tuple(previews),
            tuple(passed),
            tuple(excluded),
            mono_filters=tuple(sorted({a["filter"] for a in artifacts if a["kind"] == "SOLVED_MONO_FITS"})),
        )
    except Exception as exc:
        if not staging.exists():
            raise
        return _failure_result(
            staging=staging,
            evidence=evidence,
            code=getattr(exc, "code", "COMET_PROJECT_FAILED"),
            message=str(exc),
            sources=sources,
            layout=layout,
            records=records,
            passed=passed,
            excluded=excluded,
        )


def _run_single_project(
    request: ProjectE2ERequest,
    *,
    solver_backends: Sequence[SolverBackend],
    progress: ProgressCallback | None = None,
    reproject_provider: ReprojectProvider | None = None,
    panel_runner: PanelRunner = run_e2e_stages,
    color_builder: ColorBuilder = build_color_product,
) -> ProjectE2EResult:
    """Run a complete multi-target project and commit one final directory.

    Several targets are the panels of one mosaic: the canvas is planned
    before they run, each integrates onto its window of it, and every
    filter's mosaic is assembled there."""

    base = request.e2e_request
    if base.pipeline_parameters.grouping_keyword_root is None:
        # The shared calibration and every target run read WBPP grouping
        # keywords below the same folder: the ancestor of all project inputs.
        request = replace(
            request,
            e2e_request=replace(
                base,
                pipeline_parameters=replace(
                    base.pipeline_parameters,
                    grouping_keyword_root=grouping_keyword_root(
                        (
                            *base.light_files,
                            *base.flat_files,
                            *base.dark_files,
                            *base.bias_files,
                            *base.master_bias_files,
                            *base.master_dark_files,
                            *base.master_flat_files,
                        )
                    ),
                ),
            ),
        )
    output, evidence, layout, sources, explicit_selection, run_digests = _check_project_request(request, solver_backends)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", suffix=PROJECT_STAGING_SUFFIX, dir=output.parent))
    # The published directory holds only the final channels, ``previews`` and
    # ``receipt.json`` at its top level; every intermediate stage lives under
    # ``details`` so the result reads at a glance.
    details = staging / DETAILS_DIRECTORY
    details.mkdir()
    records: dict[str, Any] = {
        "subruns": [],
        "mosaics": {},
        "finalSolves": {},
        "alignment": {},
        # The panel runs record the same verdict; here it is visible at the
        # project level without opening a run receipt.
        "sourceExtraction": dict(cached_extraction_self_test()),
    }
    passed: list[str] = []
    excluded: list[str] = []
    project_progress = _ProjectProgress(layout, request.e2e_request, progress)
    run = _ProjectRun(request, output, evidence, layout, sources, staging, details, records, passed, excluded, project_progress)
    try:
        shared = _prepare_shared_calibration(run)
        canvas_plan = None
        if layout.is_mosaic:
            canvas_plan = _plan_canvas_stage(run, solver_backends)
            if isinstance(canvas_plan, ProjectE2EResult):
                return canvas_plan
        targets = _run_target_panels(
            run, shared, explicit_selection, run_digests, solver_backends, panel_runner,
            canvas=canvas_plan.projection if canvas_plan is not None else None,
        )
        if isinstance(targets, ProjectE2EResult):
            return targets
        panels_by_filter, panel_quality_by_path = targets
        if canvas_plan is not None:
            mosaics = _canvas_mosaic_stage(run, panels_by_filter, canvas_plan, _catalog_verifier(solver_backends))
            if isinstance(mosaics, ProjectE2EResult):
                return mosaics
            final_sources, final_quality = mosaics
            aligned = _canvas_channels(run, final_sources, final_quality)
        else:
            final_sources, final_quality = _single_panel_products(run, panels_by_filter, panel_quality_by_path)
            aligned = _align_channels(run, final_sources, final_quality, reproject_provider)
        stable = _stable_products(run, final_sources, final_quality, aligned, reproject_provider)
        super_luminance = _super_luminance_stage(run, final_sources, aligned)
        color = _render_previews_and_color(run, final_sources, aligned, color_builder, super_luminance)
        return _verify_and_publish(run, panels_by_filter, final_sources, aligned, color, super_luminance, stable)
    except (ProjectE2EError, E2EError, ColorProductError, CalibrationError, OSError) as error:
        if not staging.exists():
            raise
        code = getattr(error, "code", "PROJECT_EXECUTION_FAILED")
        try:
            _verify_sources(sources)
        except Exception as drift:
            code = getattr(drift, "code", "SOURCE_CHANGED")
            error = drift
        return _failure_result(
            staging=staging,
            evidence=evidence,
            code=str(code),
            message=str(error),
            sources=sources,
            layout=layout,
            records=records,
            passed=passed,
            excluded=excluded,
        )
    except Exception as error:
        if not staging.exists():
            raise
        # Preserve completed science products and a bounded, path-safe stack
        # for unexpected finalization errors. Nothing is published as success.
        diagnostic = {
            "schemaVersion": 1,
            "exceptionType": type(error).__name__,
            "message": str(error)[-16_384:],
            "stack": [
                {"file": Path(frame.filename).name, "function": frame.name, "line": frame.lineno}
                for frame in traceback.extract_tb(error.__traceback__)[-32:]
            ],
        }
        diagnostic_path = staging / "diagnostics" / "unexpected-failure.json"
        diagnostic_path.parent.mkdir(exist_ok=True)
        _write_json(diagnostic_path, diagnostic)
        records["unexpectedFailure"] = {
            "diagnostic": diagnostic_path.relative_to(staging).as_posix(),
            "exceptionType": diagnostic["exceptionType"],
        }
        code = "PROJECT_UNEXPECTED_FAILURE"
        message = f"{type(error).__name__}: {error}"
        try:
            _verify_sources(sources)
        except Exception as drift:
            code = getattr(drift, "code", "SOURCE_CHANGED")
            message = str(drift)
        try:
            return _failure_result(
                staging=staging, evidence=evidence, code=str(code), message=message,
                sources=sources, layout=layout, records=records, passed=passed, excluded=excluded,
            )
        except Exception as evidence_error:
            # Sanitization or receipt serialization can itself be the defect.
            # Do not recursively invoke that writer or delete the private tree.
            message += f"; evidence publication failed: {type(evidence_error).__name__}: {evidence_error}"
            return ProjectE2EResult(
                success=False, code=str(code), state=E2EState.UNSOLVED_WORKING,
                output_directory=None, evidence_directory=str(staging),
                receipt_path=str(diagnostic_path), product_paths=(), preview_paths=(),
                passed_light_paths=tuple(passed), excluded_light_paths=tuple(excluded),
                message=message,
            )


__all__ = [
    "PROJECT_E2E_VERSION",
    "ProjectE2EError",
    "ProjectE2ERequest",
    "ProjectE2EResult",
    "ProjectLayout",
    "SciencePanel",
    "classify_project_layout",
    "project_requires_orchestration",
    "run_project_e2e",
]
