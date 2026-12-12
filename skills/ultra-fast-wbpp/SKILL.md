---
name: ultra-fast-wbpp
description: Inspect FITS or XISF acquisitions, match calibration frames, preprocess and stack astronomical projects with Ultra-Fast WBPP, then explain screening and verified linear masters. Use for local CLI or MCP operation.
---

Use the installed `ultra-fast-wbpp` CLI or the corresponding local MCP tools. Keep raw files and full receipts on the host. For an existing run, go straight to `inspect_result`.

1. Use `analyze_project` or `inventory --summary --compact --preset desktop-default -- <inputs...>`. Report exposures per target and filter. Dates are capture dates, which can split an observing night at midnight. Treat missing matches and warnings separately. Never guess a MasterDark bias declaration.
2. Use `plan_project` or `run-project --preflight --preset desktop-default --output <new-dir> -- <inputs...>`. A ready plan covers configuration and inputs. Actual screening and sky verification happen in the run. Keep explicit user settings. A supplied recipe replaces the preset. For a desktop project request use `run-project --preflight --request-json <file>` directly.
3. Start processing only within the requested scope. Use `start_project` or replace `--preflight` with `--detach --job-key <key>`. Keep the same arguments and key when retrying a lost response. Retain the job ID. Use `get_job` or `status <jobId>` with sensible waits. An unreachable supervisor needs inspection before another launch. Use `cancel_job` or `cancel <jobId>` for a requested stop.
4. On completion use `inspect_result` with `verify=true` or `inspect <output-dir> --verify`. Report admitted time and exclusions where available, the solver evidence and any suspect channels. Preserve the distinction between a successful historical receipt, present artifacts and verified hashes. Inspect the reported evidence directory on failure. Keep earlier outputs intact.
5. Request `offset=0` to see the first 20 screening decisions needing attention. Fetch one relevant preview using `get_preview` with its listed relative path. In a shell, view the listed preview file directly. Avoid putting base64, full inventories or receipts into chat. Use previews to explain defects and the measured evidence to assess quality.

Consult `schema recipe`, `schema request` or `schema tools` on demand. For catalog setup, report what is missing and follow the user's download and provider-term permissions.
