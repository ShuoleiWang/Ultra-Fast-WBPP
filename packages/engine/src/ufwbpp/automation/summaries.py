"""Small project views. Full frame lists and measurement evidence stay on disk."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any, Sequence

from ..calibration.preflight import inspect_inventory_calibration
from ..models import AssetRole, AssetStatus, ProjectInventory
from ..recipe import Recipe

if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from ..solvers.base import SolverBackend
    from ..workflows.project import ProjectE2ERequest


def inventory_summary(inventory: ProjectInventory, recipe: Recipe) -> dict[str, Any]:
    report = inspect_inventory_calibration(inventory, recipe)
    # A temperature change can split one night into many calibration groups.
    # Merge only Lights with the same matching result, keeping exposure lengths
    # separate. An OSC exposure counts once even though it yields three planes.
    from ..workflows.project import ProjectE2EError, classify_project_layout

    matches = {g["groupId"]: g for g in report["groups"]}
    try:
        layout = classify_project_layout(inventory)
        targets = {path: p.target for p in layout.panels for path in p.light_files}
    except ProjectE2EError as error:
        targets = {}
        report["issues"].append({"code": error.code, "severity": "ERROR", "message": str(error)})
    grouped = defaultdict(Counter)
    for asset in inventory.assets:
        if asset.role != AssetRole.LIGHT or asset.status != AssetStatus.READY:
            continue
        group = matches.get(asset.group_id)
        if not group:
            continue
        pairs = tuple((role, m["rawCount"], m["masterCount"]) for role, m in group["matches"].items())
        key = (targets.get(asset.path, asset.target), asset.filter_name, asset.exposure_seconds, group["status"], pairs)
        grouped[key][(asset.observed_at or "unknown")[:10]] += 1
    groups = [
        {
            "target": target,
            "filter": name,
            "lights": sum(dates.values()),
            "byDate": dict(dates),
            "exposureSeconds": seconds,
            "totalSeconds": seconds * sum(dates.values()) if seconds is not None else None,
            "status": status,
            "matches": {role: {"raw": raw, "master": master} for role, raw, master in pairs},
        }
        for (target, name, seconds, status, pairs), dates in grouped.items()
    ]
    counts = Counter(i["code"] for i in report["issues"])
    examples = {i["code"]: i for i in reversed(report["issues"])}
    return {
        "schemaVersion": 1,
        "projectId": inventory.project_id,
        "counts": {role: n for role, n in inventory.counts.items() if n},
        "calibration": report["status"],
        "groups": groups,
        "issues": [
            {
                "code": code,
                "count": n,
                "severity": examples[code]["severity"],
                "message": examples[code]["message"][:400],
            }
            for code, n in counts.items()
        ],
    }


def preflight_summary(
    plan: ExecutionPlan, request: ProjectE2ERequest, solvers: Sequence[SolverBackend]
) -> dict[str, Any]:
    from ..workflows.project import preflight_project

    output, layout = preflight_project(request, solvers)
    run = request.e2e_request
    return {
        "schemaVersion": 1,
        "status": "READY",
        "planId": plan.plan_id,
        "outputDirectory": str(output),
        "recipeDigest": run.recipe_digest,
        "selectionPolicy": run.selection.policy,
        "calibration": plan.recipe.calibration.serializable(),
        "drizzle": plan.recipe.drizzle.serializable(),
        "combination": plan.recipe.integration.combination,
        "superLuminance": run.super_luminance,
        "colorLuminance": run.color_luminance,
        "solvers": [backend.descriptor.backend_id for backend in solvers],
        "mosaic": layout.is_mosaic,
        "targets": list(layout.target_keys),
        "panels": [{"target": p.target, "filter": p.filter_name, "lights": len(p.light_files)} for p in layout.panels],
        "warnings": list(dict.fromkeys(i.code for i in plan.issues)),
        "pending": ["screening", "registration", "catalogVerification", "publication"],
    }
