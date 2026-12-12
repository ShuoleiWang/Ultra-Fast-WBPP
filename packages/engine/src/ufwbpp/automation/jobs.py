"""One detached supervisor per project. Cancellation always targets its own child."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any
import uuid

from .. import platform
from ..errors import RuntimeConfigurationError
from ..integrity import canonical_json_document
from ..path_budget import PROJECT_STAGING_SUFFIX


def _directory(job_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise RuntimeConfigurationError("JOB_INVALID", "expected a jobId returned by start")
    return platform.current().data_root().resolve() / "jobs" / job_id


def engine_command() -> list[str]:
    return [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "ufwbpp"]


def _write(folder: Path, status: str, **fields: Any) -> dict[str, Any]:
    record = {"schemaVersion": 1, "jobId": folder.name, "status": status, **fields}
    temporary = folder / "state.tmp"
    temporary.write_bytes(canonical_json_document(record))
    os.replace(temporary, folder / "state.json")
    return record


def _last_event(folder: Path, kind: str) -> dict[str, Any] | None:
    # Polling costs at most one tail read, independent of the number of frames.
    try:
        with (folder / "diagnostics.log").open("rb") as stream:
            stream.seek(max(0, stream.seek(0, os.SEEK_END) - 65536))
            lines = stream.read().splitlines()
    except FileNotFoundError:
        return None
    for line in reversed(lines):
        try:
            item = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(item, dict) and isinstance(item.get(kind), dict):
            return item[kind]
    return None


def status(job_id: str, *, cancel: bool = False, scope: str | None = None) -> dict[str, Any]:
    folder = _directory(job_id)
    state = folder / "state.json"
    try:
        if scope is not None and (folder / "scope").read_text() != scope:
            raise RuntimeConfigurationError("JOB_UNKNOWN", "unknown job for this workspace")
        record = json.loads(state.read_bytes())
    except FileNotFoundError as error:
        raise RuntimeConfigurationError("JOB_UNKNOWN", "unknown jobId") from error
    if record["status"] in ("STARTING", "RUNNING"):
        if cancel:
            (folder / "cancel").touch()
        if time.time() - state.stat().st_mtime > 60:
            record["status"] = "UNREACHABLE"
        elif (folder / "cancel").exists():
            record["status"] = "CANCELLING"
        record["progress"] = _last_event(folder, "event")
    return record


def start(arguments: list[str], *, key: str | None = None, scope: str = "") -> dict[str, Any]:
    # A caller may replay its submission after losing the response. Only the
    # process which created this private directory is allowed to start a run.
    identity = [scope, str(Path.cwd()), key, arguments]
    job_id = hashlib.sha256(canonical_json_document(identity)).hexdigest()[:32] if key else uuid.uuid4().hex
    folder = _directory(job_id)
    try:
        folder.mkdir(parents=True, mode=0o700)
    except FileExistsError:
        return status(job_id, scope=scope)
    (folder / "scope").write_text(scope)
    record = _write(folder, "STARTING")
    try:
        with (folder / "supervisor.log").open("wb") as log:
            subprocess.Popen(
                [*engine_command(), "_supervise", job_id, *arguments],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"},
                **platform.current().child_process_options().popen_kwargs(),
            )
    except OSError as error:
        _write(folder, "FAILED", error={"code": "JOB_START_FAILED", "message": str(error)})
        raise
    return record


def record_staging(job_id: str, path: Path) -> None:
    """Identify the exact temporary directory to reclaim after cancellation."""
    info = path.stat()
    (_directory(job_id) / "staging.json").write_bytes(
        canonical_json_document({"path": str(path), "device": info.st_dev, "inode": info.st_ino})
    )


def _remove_cancelled_staging(folder: Path) -> None:
    record = folder / "staging.json"
    if not record.is_file():
        return
    identity = json.loads(record.read_bytes())
    path = Path(identity["path"])
    if not path.name.endswith(PROJECT_STAGING_SUFFIX) or not path.is_dir() or (path / "receipt.json").exists():
        return
    info = path.lstat()
    if not path.is_symlink() and (info.st_dev, info.st_ino) == (identity["device"], identity["inode"]):
        platform.remove_tree(path)


def _stop(process: subprocess.Popen[Any]) -> None:
    if os.name == "posix":
        # The CLI's SIGTERM handler also stops solvers in private sessions.
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            pass
    platform.current().kill_process_tree(process)


def supervise(job_id: str, arguments: list[str]) -> int:
    folder = _directory(job_id)
    (folder / "owner").touch(exist_ok=False)
    try:
        _run(folder, arguments)
    except Exception as error:
        _write(folder, "FAILED", error={"code": "JOB_FAILED", "message": str(error)})
        raise
    return 0


def _run(folder: Path, arguments: list[str]) -> None:
    result = folder / "result.json"
    cancelled = False
    with result.open("xb") as out, (folder / "diagnostics.log").open("xb") as log:
        with subprocess.Popen(
            [*engine_command(), "run-project", "--progress-json", "--owned-job", folder.name, *arguments],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=log,
            **platform.current().child_process_options().popen_kwargs(),
        ) as child:
            _write(folder, "RUNNING")
            beat = time.monotonic()
            while child.poll() is None:
                if (folder / "cancel").exists():
                    event = _last_event(folder, "event") or {}
                    if event.get("scope") == "project" and event.get("stage") == "publish":
                        break  # wait for the atomic commit and its result
                    cancelled = True
                    _stop(child)
                    break
                if time.monotonic() - beat > 5:
                    (folder / "state.json").touch()
                    beat = time.monotonic()
                time.sleep(0.25)
    # A completed publication wins a concurrent cancellation request.
    if child.returncode in (0, 3) and result.stat().st_size:
        data = json.loads(result.read_bytes())
        summary = {
            k: data[k] for k in ("code", "state", "outputDirectory", "evidenceDirectory", "receiptPath", "message")
        }
        _write(folder, "COMPLETED" if data["success"] else "FAILED", **summary)
    elif cancelled:
        _remove_cancelled_staging(folder)
        _write(folder, "CANCELLED")
    else:
        error = _last_event(folder, "error") or {
            "code": "ENGINE_EXITED",
            "message": f"engine exited with status {child.returncode}",
        }
        _write(folder, "FAILED", error=error)
