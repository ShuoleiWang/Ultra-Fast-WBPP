"""Error types shared across layers.

An error class lives here when modules on different layers raise it: the
pipeline and the path budget raise the same fail-closed configuration error as
the runtime composition root, and must not import that root to do so.
"""

from __future__ import annotations

from typing import Any


class RuntimeConfigurationError(RuntimeError):
    """Stable fail-closed error raised before E2E pixel execution starts."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


HINTS = {
    "INVALID_ARGUMENTS": "Use --help on the command to check its options.",
    "PROJECT_RESULT_INVALID": "Check that this is a complete project directory with its original receipt and products.",
    "OUTPUT_EXISTS": "Choose a fresh output directory.",
    "FAILURE_OUTPUT_EXISTS": "Inspect the .unsolved evidence and use a new output name.",
    "SOLVER_UNAVAILABLE": "Check doctor --json and catalog doctor --json before retrying.",
    "RECIPE_INVALID": "Check schema recipe and run-project --preflight.",
    "PROJECT_REQUEST_INVALID": "Check schema request.",
    "PLAN_CONTRACT_INVALID": "Check inventory --summary for calibration matches and blocking issues.",
}


def failure(error: Exception) -> dict[str, Any]:
    """One diagnostic form for a CLI line and an MCP tool execution error."""
    code = getattr(error, "code", None)
    if isinstance(error, FileExistsError):
        code = "OUTPUT_EXISTS"
    elif not isinstance(code, str) or not code:
        code = "IO_ERROR" if isinstance(error, OSError) else "INTERNAL_ERROR"
    detail = {"code": code, "message": str(error)}
    if code in HINTS:
        detail["hint"] = HINTS[code]
    if getattr(error, "path", None):
        detail["path"] = str(error.path)
    return {"ok": False, "error": detail}


__all__ = ["HINTS", "RuntimeConfigurationError", "failure"]
