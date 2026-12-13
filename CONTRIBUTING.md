# Contributing to CaptureIQ3D

Thank you for considering a contribution. CaptureIQ3D is an open-source,
MIT-licensed project; contributions are accepted under the same license.

## Ground rules

- **Be honest about evidence.** Never fabricate metrics, screenshots,
  citations, poses, or reconstruction claims. Every reported number must
  trace to an actual computation on recorded data.
- **Keep the mirror in sync.** `src/captureiq/` is authoritative; the
  top-level `captureiq/` mirror must stay byte-identical (verified by the
  test suite and by file comparison).
- **Offline and CPU-only.** No new dependencies may require GPU, network
  access, or non-CPU acceleration unless explicitly agreed.
- **No publishing.** This project does not publish to any remote service.

## Development setup (Windows)

```powershell
conda create -n phd-agent python=3.11
conda activate phd-agent
conda install numpy opencv-python-headless pillow networkx matplotlib reportlab fastapi uvicorn pydantic pytest httpx
```

Or from a checkout:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

## Running tests

```powershell
conda run -n phd-agent python -m pytest tests -q
```

Public release baseline: **416 passed, 1 environment-dependent skip**.

## Code style

- Python 3.11+ with type hints where practical.
- Follow the existing module style (docstrings, dataclass usage).

## Submitting changes

1. Create a branch or work on the current tree.
2. Ensure the full test suite passes and the mirror is in sync.
3. Update `PROJECT_STATE.md`, `DECISIONS.md`, `TEST_RESULTS.md`, and
   `HANDOFF.md` when a milestone or decision is completed.
4. Commit with a descriptive message, e.g. `M9: ...`.
5. Never push; release work is local only.

## Reporting bugs

Open a local issue tracker entry (no remote) or describe the problem in the
handoff. Include reproduction steps, environment details, and the exact
command output.

## License

By contributing, you agree that your contributions are licensed under the
MIT License (see [LICENSE](LICENSE)).
