"""Discoverable request shapes. Scientific constraints stay in Recipe and runtime."""

from __future__ import annotations

from typing import Any

ROLES = ("LIGHT", "FLAT", "DARK", "BIAS", "MASTER_FLAT", "MASTER_DARK", "MASTER_BIAS")
SOLVER_HINTS = ("raDegrees", "decDegrees", "fieldOfViewDegrees", "searchRadiusDegrees")
DESKTOP = {
    "calibration": {"workflow": "mono-standard-v1", "bias": "OPTIONAL"},
    "selection": {"policy": "unattended-v2"},
}


def object_schema(properties: dict[str, Any], *required: str) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def recipe_schema() -> dict[str, Any]:
    from ..recipe import COLOR_LUMINANCES, COMBINATIONS, Recipe, Requirement
    from ..selection.parameters import POLICIES, PRIORITIES

    recipe = Recipe()
    # Discover the wire names of optional blocks too. They are deliberately
    # absent from the serialized default recipe to preserve historical digests.
    properties = {}
    for name, block in (
        ("calibration", recipe.calibration),
        ("solver", recipe.solver),
        ("drizzle", recipe.drizzle),
        ("selection", recipe.selection),
        ("integration", recipe.integration),
        ("color", recipe.color),
        ("properCoaddition", recipe.proper_coaddition),
        ("superLuminance", recipe.super_luminance),
        ("localNormalization", recipe.local_normalization),
    ):
        types = {str: "string", bool: "boolean", int: "integer", float: "number", list: "array"}
        fields = {key: {"type": types[type(value)], "default": value} for key, value in block.serializable().items()}
        properties[name] = object_schema(fields)
    for name, key, values in (
        ("selection", "policy", POLICIES),
        ("selection", "priority", PRIORITIES),
        ("integration", "combination", COMBINATIONS),
        ("color", "luminance", COLOR_LUMINANCES),
        ("calibration", "workflow", ("strict-v1", "mono-standard-v1")),
        *(("calibration", role, tuple(Requirement)) for role in ("flat", "bias", "dark")),
    ):
        properties[name]["properties"][key]["enum"] = list(values)
    properties.update(
        {
            "schemaVersion": {"const": 1},
            "outputFormat": {"enum": ["FITS", "XISF"]},
            "overwrite": {"type": "boolean"},
            "reviewApprovals": {"type": "array"},
            "rawFrameMetadataOverrides": {"type": "array"},
        }
    )
    return object_schema(properties)


def request_schema() -> dict[str, Any]:
    path = {"type": "string", "minLength": 1}
    source = object_schema(
        {
            "sourceId": {"type": "string"},
            "hostPath": path,
            "recursive": {"type": "boolean"},
            "expectedRole": {"enum": list(ROLES)},
        },
        "hostPath",
        "expectedRole",
    )
    return object_schema(
        {
            "schemaVersion": {"const": 1},
            "sources": {"type": "array", "minItems": 1, "items": source},
            "outputDirectory": path,
            "projectName": {"type": "string"},
            "recipe": recipe_schema(),
            "solverHints": object_schema({key: {"type": "number"} for key in SOLVER_HINTS}),
            "execution": object_schema({"workers": {"type": "integer", "minimum": 1}}),
            "selection": {"type": "object", "description": "Explicit selection-v1 decisions from Blink."},
            "reviewSelections": {
                "type": "array",
                "items": object_schema(
                    {
                        "sourceSha256": {"type": "string"},
                        "gatePolicyDigest": {"type": "string"},
                    },
                    "sourceSha256",
                    "gatePolicyDigest",
                ),
            },
        },
        "schemaVersion",
        "sources",
        "outputDirectory",
    )


TOPICS = ("request", "recipe", "result", "progress", "errors", "tools", "functions")


def tools() -> list[dict[str, Any]]:
    path = {"type": "string", "minLength": 1}
    inputs = {
        "inputs": {"type": "array", "items": path, "minItems": 1, "description": "FITS/XISF files or directories."},
        "recipePath": {**path, "description": "Optional full recipe file replacing desktop defaults."},
    }
    project = {**inputs, "outputDirectory": {**path, "description": "New directory on the local machine."}}
    job = object_schema({"jobId": path}, "jobId")
    specs = (
        (
            "analyze_project",
            "Group Light exposures by date and filter. Check calibration matches.",
            object_schema(inputs, "inputs"),
        ),
        (
            "plan_project",
            "Preflight a project with the same options as start_project. No files published.",
            object_schema(project, "inputs", "outputDirectory"),
        ),
        (
            "start_project",
            "Start a detached project. Reuse jobKey for retries of the same request.",
            object_schema({**project, "jobKey": path}, "inputs", "outputDirectory", "jobKey"),
        ),
        ("get_job", "Read a detached project's latest progress or final result location.", job),
        ("cancel_job", "Request cancellation of a running project. Poll get_job until terminal.", job),
        (
            "inspect_result",
            "Summarize a project or .unsolved receipt. Set offset to page through screening records.",
            object_schema(
                {
                    "directory": path,
                    "verify": {"type": "boolean", "description": "Hash the final artifacts."},
                    "offset": {"type": "integer", "minimum": 0},
                },
                "directory",
            ),
        ),
        (
            "get_preview",
            "Return one PNG artifact or reviewPreview from inspect_result as a bounded JPEG.",
            object_schema({"directory": path, "relativePath": path}, "directory", "relativePath"),
        ),
    )
    return [
        {
            "name": name,
            "description": description,
            "inputSchema": schema,
            "annotations": {"readOnlyHint": name not in ("start_project", "cancel_job")},
        }
        for name, description, schema in specs
    ]


def describe(topic: str) -> Any:
    if topic == "recipe":
        return recipe_schema()
    if topic == "request":
        return request_schema()
    if topic == "errors":
        from ..errors import HINTS

        return {
            "example": {"ok": False, "error": {"code": "OUTPUT_EXISTS", "message": "destination must be new"}},
            "hints": HINTS,
        }
    if topic == "progress":
        event = {
            "stage": {"type": "string"},
            "status": {"type": "string"},
            "current": {"type": "integer"},
            "total": {"type": "integer"},
            "message": {"type": "string"},
            "overallFraction": {"type": "number"},
            "scope": {"type": "string"},
            "panelId": {"type": "string"},
            "panelCount": {"type": "integer"},
            "panelIndex": {"type": "integer"},
            "panelTarget": {"type": "string"},
            "panelFilter": {"type": "string"},
        }
        return object_schema(
            {
                "type": {"const": "progress"},
                "event": object_schema(event, "stage", "status", "current", "total", "message"),
            },
            "type",
            "event",
        )
    if topic == "result":
        text = {"type": "string"}
        optional = {"type": ["string", "null"]}
        fields = {
            "success": {"type": "boolean"},
            "code": text,
            "state": {"enum": ["SOLVED", "UNSOLVED_WORKING"]},
            "outputDirectory": optional,
            "evidenceDirectory": optional,
            "receiptPath": text,
            "message": optional,
            "colorProductPath": optional,
            **{
                key: {"type": "array", "items": text}
                for key in ("productPaths", "previewPaths", "passedLightPaths", "excludedLightPaths", "monoFilters")
            },
        }
        return object_schema(fields, *fields)
    if topic == "functions":
        return [
            {
                "type": "function",
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["inputSchema"],
                "strict": False,
            }
            for tool in tools()
        ]
    return tools()
