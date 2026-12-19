# AGENTS.md — AI Harness Contract

## Mission
Improve this motor-vibration research application without weakening numerical correctness, reproducibility, or explicit uncertainty. GitHub Copilot agents must work from an issue/spec, make the smallest reviewable patch, and attach evidence.

## Non-negotiable rules
1. Never represent synthetic signals or proxy geometry as measured motor data or validated CAD.
2. Keep physics/numerics independent from Qt, Matplotlib, Plotly, PyVista, and file dialogs.
3. ROSS is a numerical engine only. Do not call ROSS `plot*`, `show*`, or Plotly rendering APIs.
4. Do not mutate third-party global state at import time. Compatibility workarounds require an ADR, targeted test, and cleanup.
5. Every new formula needs units, domain assumptions, reference, boundary tests, and a deterministic seed where randomness exists.
6. Every bug fix begins with a failing regression test.
7. No network access in tests. CWRU data is user-supplied; do not silently download or fabricate it.
8. GUI work must keep computations off the UI thread and surface actionable error messages.

## Required workflow
- Author: read `docs/specification.md`, select a task from `docs/backlog.md`, write/update tests, implement, run gates.
- Reviewer: use `.github/prompts/review.prompt.md`; challenge units, shapes, axes, dependency boundaries, and synthetic/real labels.
- Evaluator: run `python tools/harness.py`; compare `reports/harness-report.json` to acceptance criteria.
- Human: approves changes affecting physical assumptions, dependency pins, public APIs, or reference baselines.

## Definition of done
- `python tools/harness.py` exits 0.
- Changed behavior has tests and documentation.
- No GUI/Plotly import in numerical modules.
- All generated numerical output is finite and shape-consistent.
- Assumptions and limitations remain visible to users.
