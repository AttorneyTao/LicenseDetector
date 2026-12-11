# Execution and Delivery

## Choose an existing entry point

Prefer the installed `licensedetector-batch-audit` workflow for an authorized server spreadsheet batch. Its current server reference and worker define the approved host, separate batch directories, state handling, input/output verification and existing email preference. Reuse that context without copying credentials into this skill.

The companion contains a standing user instruction to email requested server audit results by default unless opted out. Honor that instruction when it applies; use its configured recipient or a new recipient explicitly supplied by the user. This standing preference does not authorize scans during code review, documentation, skill creation, testing or deployment.

When the companion is unavailable, discover the approved endpoint or checkout from the current task and use the application's native entry points. Do not assume a server, credential, recipient or deployment status from historical notes.

## Local CLI

Run from an isolated batch working directory with its own `input.xlsx`, `outputs`, `logs` and `temp`. Invoke the selected application's existing entry point using its documented working-directory requirements. Do not overwrite the project's sample/production input or change code to accept a different location.

Typical application entry points, from the configured project execution environment:

```bash
uv run main.py
uv run main.py --font
```

Use the approved server worker or established checkout-linking method to reconcile relative application paths with batch isolation. Do not invent import-path rewrites or a new deployment arrangement merely to run a batch. Local CLI normally exports a timestamped workbook and `outputs/output_latest.xlsx`.

## Existing HTTP service

Use an already running, approved service. Starting or deploying a new service is a separate action unless requested.

```bash
curl --fail-with-body -X POST "$LICENSEDETECTOR_URL/api/v1/analyze-and-download" \
  -F 'file=@input.xlsx' --output result.xlsx
```

`LICENSEDETECTOR_URL` is a shell variable for this example, not an application configuration key. Set it to the verified endpoint. Check the HTTP status and spreadsheet Content-Type before treating the response body as Excel.

For authorized email delivery, the non-streaming API accepts an email form field:

```bash
curl --fail-with-body -X POST "$LICENSEDETECTOR_URL/api/v1/analyze" \
  -F 'file=@input.xlsx' -F "email=$AUDIT_RECIPIENT"
```

Resolve `AUDIT_RECIPIENT` from the current request or applicable standing authorization. Sender credentials remain server-side. Check `email_sent`; HTTP 200 and a successful analysis status can coexist with email failure.

| Endpoint | Actual behavior |
| --- | --- |
| `analyze-and-download` | One audit, then native Excel attachment. |
| `analyze` | Audit, export and email, then JSON with delivery status. |
| `analyze-stream` | Audit and plain-text logs; no final Excel export. |
| `analyze-stream-email` | Text logs, native export and authorized email delivery. |
| `analyze-stream-download` | Currently waits for an Excel attachment; do not expect mixed logs and binary content. |
| `/api/v1/logs/live` | Global process-level SSE activity, not durable or strictly isolated job state. |
| `/health` | API liveness only, not readiness of registries, models or SMTP. |

All batch endpoints accept Excel multipart uploads. JSON component arrays and per-row font mode are not current batch API inputs.

## Avoid accidental duplicate work

The current Web download UI first calls `analyze-stream`, then clicking download resubmits to `analyze-and-download`. Use a single download request when one audit and one file are required. An independent SSE subscription can monitor activity without creating another audit.

Do not interpret localStorage history, a log `job_id`, or a disconnected browser as a recoverable server job. Request cancellation does not establish that background processing stopped. For server workers, inspect the existing batch state and process before retrying.

When SMTP fails after a completed export, retain that workbook and retry only the authorized delivery. If sending was interrupted or state is ambiguous, inspect send state/logs before resending. Existing `email_sent=true` must not cause a duplicate send.

## Execution record

Keep input hash, row/source mapping, selected application revision, invocation mode, batch location/request correlation, timestamps, output hash and actual delivery state. Store records in a task-owned location outside upstream version control. A user request to confirm startup permits a startup-only handoff; do not claim completion or sending before evidence exists.
