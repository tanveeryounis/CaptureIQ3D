# Security Policy

## Supported versions

CaptureIQ3D 0.1.0 (local source release). Security fixes apply to the
current release line only.

## Scope

- The local web application and CLI (`python -m captureiq`, `captureiq`).
- All endpoints under `/api/*`.
- The export endpoints for CSV/JSON/HTML/PDF.

## Security properties (verified)

- The server is restricted to loopback hosts (`127.0.0.1`, `localhost`,
  and `::1`). Non-loopback CLI hosts are rejected.
- The ASGI application also rejects HTTP peers outside loopback addresses
  as a defence against unsafe direct server invocation.
- The API rejects path traversal (`..`) and unsafe characters in session
  IDs (hex regex) for export paths.
- Export format is constrained by a routing-level pattern
  (`{csv|json|html|pdf}`); unsupported formats return 404.
- `Content-Disposition` filenames are sanitized before use.
- The application never makes outbound network calls; all processing is
  local (CPU only).
- SQLite connections are opened with `check_same_thread=False` and a busy
  timeout, because FastAPI runs sync endpoints in a threadpool while the
  lifespan creates the connection.

## Reporting a vulnerability

This is an offline, local-only project with no remote issue tracker. Report
suspected vulnerabilities by inspecting the code and reproducing locally,
or contact the project maintainer directly. Please include reproduction
steps and environment details.

## Known limitations

- The application reads and writes local project directories; network
  exposure is blocked by both CLI and application-level loopback guards.
- SQLite stores data in the working directory; delete `analysis.db` to
  reset state.
