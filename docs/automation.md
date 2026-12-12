# Local automation

Ultra-Fast WBPP accepts the same project options for a preflight, a foreground run and a detached run. The local MCP server exposes seven operations over stdio. The application needs no model credentials or separate server installation.

## From the desktop

Open **MCP** in the toolbar. Choose the folders containing the sources, recipes and intended output parent. Review the command and folder grants, copy the configuration into a trusted local MCP client, then reconnect the client. This exports configuration only. The app leaves the client's files alone.

Clients that use an `mcpServers` object can use this form with a CLI on their PATH.

```json
{
  "mcpServers": {
    "ufwbpp": {
      "command": "ultra-fast-wbpp",
      "args": ["mcp", "--root", "/data/astro"]
    }
  }
}
```

For a client with separate command and arguments fields, copy the two values individually. Repeat `--root` for another allowed directory. Relative paths start in the first root. On a frozen installation use the absolute command the desktop shows. No network listener is created. The client can send returned metadata and requested previews to its model. Grant only the folders it should use. The engine retains its existing offline solver and catalog policy. The server never accepts provider terms on the user's behalf.

A freshly unpacked application can take longer on its first launch while the operating system checks its libraries. Open the desktop first or run `ultra-fast-wbpp schema tools` once before connecting a client with a short startup timeout.

## From a shell

For an assistant with terminal access the [operator skill](../skills/ultra-fast-wbpp/SKILL.md) is self-contained. A first project can be examined without creating output.

```sh
ultra-fast-wbpp inventory --summary --compact --preset desktop-default -- /data/astro/raw
ultra-fast-wbpp run-project --preflight --preset desktop-default --output /data/astro/result -- /data/astro/raw
```

The preset selects `mono-standard-v1`, optional Bias and Dark, required Flat, and `unattended-v2` automatic screening. It represents the desktop's initial defaults, independent of saved UI choices. Without a preset or recipe the CLI keeps `strict-v1` and `legacy-gate`. A recipe file replaces the preset. An existing version 1 request can be used unchanged with `run-project --preflight --request-json project.json` and then `run-project --detach --request-json project.json`.

`plan` remains a stage capability report. Project preflight checks the actual request, source roles, solver choice, selection, layout and output names. It creates no project directory and skips catalog provisioning. A missing local catalog may block it. Readiness is a snapshot. The run checks again and still has to pass screening, registration, solving and publication.

```sh
ultra-fast-wbpp run-project --detach --job-key first-stack --preset desktop-default --output /data/astro/result -- /data/astro/raw
ultra-fast-wbpp status JOB_ID
ultra-fast-wbpp inspect /data/astro/result --verify
```

| MCP tool | CLI | Returned data |
|---|---|---|
| `analyze_project` | `inventory --summary` | Light counts and seconds per target, filter and exposure, capture dates and matched calibration counts |
| `plan_project` | `run-project --preflight` | Effective options, panel layout, warnings and checks still pending |
| `start_project` | `run-project --detach` | Job ID for later calls |
| `get_job` | `status JOB_ID` | State, latest progress or final receipt location |
| `cancel_job` | `cancel JOB_ID` | Cancellation request or terminal state |
| `inspect_result` | `inspect DIRECTORY` | Receipt summary and product availability. Use `--offset 0` for 20 screening records at a time |
| `get_preview` | `preview DIRECTORY RELATIVE_PATH` | One listed final or review preview as a JPEG with a maximum edge of 1280 px. The CLI encodes it as base64 JSON |

MCP uses the desktop preset unless given `recipePath`. For the two project tools, pass the same `inputs`, `outputDirectory` and optional `recipePath`. Supply a fresh `jobKey` to start. Reusing a key with identical arguments in the same working directory and folder scope returns the existing job, including after completion. Keep input and recipe files available until the worker has read them.

## Reading the result

- A detached launch acknowledges submission. The job moves through `STARTING` and `RUNNING`, then `COMPLETED`, `FAILED` or `CANCELLED`. Poll after `CANCELLING`. A supervisor heartbeat older than one minute is reported as `UNREACHABLE`. Inspect the project before retrying. The supervisor exits with the run. Small job records, diagnostics and the unabridged CLI response remain in the local data root's `jobs` folder.
- Inspect the reported directory for success or the evidence directory for an unsolved project. The summary checks the receipt digest, recorded result gates and file sizes. Missing or resized products produce `INCOMPLETE`. `--verify` additionally checks SHA-256 for every final artifact. This reads the published files without rerunning astrometry. Admitted seconds sum the exposures selected per panel and filter, before pixel rejection. Older receipts may lack this breakdown. OSC channels share exposures.
- CLI argument and execution errors carry a JSON diagnostic on stderr. A foreground run with scientific failure can instead return exit code 3 with `success: false` and evidence on stdout. Inspect that evidence before trying another run.
- Use `schema` with `tools` or `functions` for the MCP definitions or Responses-style non-strict function declarations. Bind function calls to the corresponding local tools. `request` and `recipe` describe input shapes. `result` and `progress` describe foreground project output and events. `errors` gives common remediation hints. File existence and scientific constraints are checked by the engine.
