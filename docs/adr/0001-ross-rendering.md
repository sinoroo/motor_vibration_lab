# ADR-0001: ROSS computes; Matplotlib renders
Status: Accepted

ROSS 2.3.0 and Plotly 7.2.0 have template incompatibilities around removed Mapbox trace types. The application therefore treats ROSS as a numerical engine and renders returned arrays with Matplotlib. ROSS plotting APIs are prohibited. A narrowly scoped import guard remains temporary debt and must be removed when a verified compatible ROSS release is adopted.

## Amendment (2026-12-16): isolated shim with state restoration
- The guard lives only in `src/motor_vibration_lab/ross_compat.py`, the single module allowed to import Plotly. Numerical modules call `import_ross()`.
- ROSS 2.3.0 executes `plotly.io.templates.default = "ross"` on import. The shim restores both `templates.default` and the templates `__setitem__` to their prior values on success and on failure. The previous guard forced `default = "none"`, which leaked global state (AGENTS.md rule 4).
- The guard only rewrites a template when the registration error mentions `mapbox`; any other error propagates.
- `tools/harness.py` bans Plotly and GUI imports (including literal `importlib.import_module`/`__import__`) and any `.plot*()`/`.show*()` call in every non-GUI module; the shim is exempt from the Plotly ban only.
- Tests: `tests/test_ross_compat.py`, `tests/test_ross_numeric.py`, `tests/test_harness_tool.py`.
- Verified locally with Plotly 5.24.1, where the Mapbox branch is not exercised. The Plotly 7.2.0 pin in `requirements.txt` remains UNVERIFIED in this environment.

## Approved reference baseline (2026-12-17)
The project owner approved this Campbell regression baseline. It pins units (rpm) and array orientation (rows = speeds). It is a regression value for the proxy rotor, not a validation against a physical rotor.
- ROSS 2.3.0, proxy rotor in `ross_numeric.py`, 0 rpm: first whirl pair ≈ 5556.7 rpm (±1 %), forward and backward equal at standstill, splitting with speed. Test: `tests/test_ross_numeric.py`.
- Changing the rotor model, ROSS version or this value requires a new human approval.
