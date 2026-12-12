"""Local stdio MCP, limited to initialization, ping and tools.

Keep the frozen desktop engine self-contained. The project commands still own
request parsing, validation, status codes and all scientific work.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from .. import __version__
from ..errors import RuntimeConfigurationError, failure
from ..integrity import canonical_json
from . import jobs
from .contracts import tools
from .results import inspect_result, preview

_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")


def _validate(name: str, values: dict[str, Any]) -> None:
    schema = next((tool["inputSchema"] for tool in tools() if tool["name"] == name), None)
    if not schema or not isinstance(values, dict) or set(values) - schema["properties"].keys():
        raise ValueError("unknown tool or argument")
    for field in schema["required"]:
        if field not in values:
            raise ValueError(f"missing {field}")
    for key, value in values.items():
        kind = schema["properties"][key]["type"]
        if kind == "array":
            if not isinstance(value, list) or not value or not all(isinstance(p, str) and p.strip() for p in value):
                raise ValueError("inputs must be a nonempty array of paths")
        elif kind == "string" and not (isinstance(value, str) and value.strip()):
            raise ValueError(f"{key} must be a nonempty string")
        elif kind == "integer" and (type(value) is not int or value < 0):
            raise ValueError(f"{key} must be a nonnegative integer")
        elif kind == "boolean" and not isinstance(value, bool):
            raise ValueError(f"{key} must be a boolean")


def _call(name: str, values: dict[str, Any], roots: list[Path]) -> dict[str, Any]:
    try:
        _validate(name, values)
    except ValueError as error:
        raise RuntimeConfigurationError("INVALID_ARGUMENTS", str(error)) from error
    scope = json.dumps(sorted(map(str, roots)))

    def local(raw: str) -> Path:
        path = (roots[0] / raw).resolve()
        if not any(path.is_relative_to(root) for root in roots):
            raise RuntimeConfigurationError("PATH_OUTSIDE_ROOT", "path is outside the configured project folders")
        return path

    if name in ("get_job", "cancel_job"):
        return jobs.status(values["jobId"], cancel=name == "cancel_job", scope=scope)
    if name == "inspect_result":
        return inspect_result(
            local(values["directory"]), verify=values.get("verify", False), offset=values.get("offset")
        )
    if name == "get_preview":
        return preview(local(values["directory"]), values["relativePath"])

    flags = (
        ["--recipe", str(local(values["recipePath"]))] if "recipePath" in values else ["--preset", "desktop-default"]
    )
    for root in roots:
        flags.extend(("--scope-root", str(root)))
    if name != "analyze_project":
        flags.extend(("--output", str(local(values["outputDirectory"]))))
    flags.extend(["--", *(str(local(path)) for path in values["inputs"])])
    if name == "start_project":
        return jobs.start(flags, key=values["jobKey"], scope=scope)
    command = ["inventory", "--summary", "--compact"] if name == "analyze_project" else ["run-project", "--preflight"]
    run = subprocess.run([*jobs.engine_command(), *command, *flags], stdin=subprocess.DEVNULL, capture_output=True)
    if run.returncode:
        for line in reversed(run.stderr.splitlines()):
            try:
                problem = json.loads(line)
            except ValueError:
                continue
            if isinstance(problem, dict) and problem.get("ok") is False:
                return problem
        raise RuntimeConfigurationError("ENGINE_EXITED", f"engine exited with status {run.returncode}")
    return json.loads(run.stdout)


def _tool_result(params: dict[str, Any], roots: list[Path]) -> dict[str, Any]:
    try:
        value = _call(params["name"], params.get("arguments", {}), roots)
    except Exception as error:
        value = failure(error)
    if value.get("type") == "image":
        return {"content": [value]}
    return {
        "content": [{"type": "text", "text": canonical_json(value).decode()}],
        "structuredContent": value,
        "isError": value.get("ok") is False,
    }


def _dispatch(message: dict[str, Any], roots: list[Path]) -> dict[str, Any] | None:
    if not isinstance(message, dict) or not isinstance(message.get("method"), str):
        return {"id": None, "error": {"code": -32600, "message": "Invalid request"}}
    if "id" not in message:
        return None
    response = {"id": message["id"]}
    method = message["method"]
    params = message.get("params", {})
    if not isinstance(params, dict):
        return {**response, "error": {"code": -32602, "message": "Invalid params"}}
    if method == "initialize":
        version = params.get("protocolVersion")
        result = {
            "protocolVersion": version if version in _VERSIONS else _VERSIONS[0],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "ultra-fast-wbpp", "version": __version__},
            "instructions": "Paths are relative to the first allowed folder. Allowed folders: "
            + json.dumps(list(map(str, roots))),
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": tools()}
    elif method == "tools/call":
        result = _tool_result(params, roots)
    else:
        return {**response, "error": {"code": -32601, "message": "Method not found"}}
    return {**response, "result": result}


def serve(roots: list[Path]) -> int:
    roots = [root.expanduser().resolve(strict=True) for root in roots]
    if not all(root.is_dir() for root in roots):
        raise RuntimeConfigurationError("INVALID_ROOT", "each --root must be a directory")
    for line in sys.stdin:
        try:
            response = _dispatch(json.loads(line), roots)
        except json.JSONDecodeError:
            response = {"id": None, "error": {"code": -32700, "message": "Parse error"}}
        if response is not None:
            print(canonical_json({"jsonrpc": "2.0", **response}).decode(), flush=True)
    return 0
