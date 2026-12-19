# Prioritized improvement backlog

## P0 — correctness and safety
- [ ] Replace Plotly template monkey-patch with a verified dependency strategy or upstream-compatible adapter. *(Partial: isolated in `ross_compat.py` with full state restoration; Plotly 7.2.0 combination still unverified — ADR-0001 amendment.)*
- [ ] Add validated dataclasses for bearing, sampling, rotor, material, mesh, and provenance. *(Done: bearing, sampling, material, mesh geometry, provenance. Open: rotor — ROSS model parameters are still hard-coded in `ross_numeric.py`.)*
- [x] Add regression tests for Campbell array orientation/units across ROSS 2.3.0. (`tests/test_ross_numeric.py`)
- [x] Guarantee `gmsh.finalize()` using `try/finally` and isolate temp files. (No temp files are written; `tests/test_gmsh_adapter.py`)

## P1 — architecture
- [x] Split Gmsh/scikit-fem from GUI into adapters. (`adapters/`)
- [ ] Run long jobs in `QThreadPool`; add progress, cancellation, and one-job-at-a-time policy. *(Done with limits: single-thread pool, one job at a time, indeterminate progress, cancel = discard result. Open: hard pre-emption via a worker process, if required.)*
- [ ] Add STEP import with explicit physical groups and material/boundary-condition mapping.
- [x] PyVista 3D: Korean overlay, geometry/mesh inputs, mesh quality info, scene cleanup, mode-shape view, disk modal on the Gmsh mesh (ADR-0003). (`tests/test_gui_smoke.py`, `tests/test_skfem_modes.py`)
- [ ] PyVista 3D, later: rotor/bearing proxy sketch from ROSS model numbers (no ROSS plotting), mode-shape animation.
- [ ] Add measured CSV schema, provenance sidecar, resampling policy, and timestamp validation. *(Partial: `validate_timestamps_s` and `Provenance(MEASURED, source=...)` exist; no CSV reader yet.)*

## P2 — verification
- [ ] Golden analytical rotor case with documented tolerances. *(FEM golden cases done in `tests/test_skfem_analytical.py`; rotor case still open.)*
- [ ] Mesh convergence study (P1 vs P2) and MAC-based mode tracking. *(Partial: P1 vs P2 convergence done — ADR-0002; MAC tracking open.)*
- [ ] CWRU opt-in importer and BPFO/BPFI envelope evaluation; dataset not bundled.
- [x] Headless Qt smoke tests and screenshot-free widget assertions. (`tests/test_gui_smoke.py`)
