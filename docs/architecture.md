# Architecture

## Dependency rule
`domain -> application -> adapters -> gui`. Imports must point inward.

- `core.py`: temporary domain module; bearing kinematics and deterministic signal analysis (`envelope_spectrum`, `amplitude_spectrum`).
- `provenance.py`: `TruthLabel` (SYNTHETIC/COMPUTED/MEASURED) and `Provenance`; every producer exports a provenance constant, and MEASURED requires a source.
- `ross_numeric.py`: anti-corruption adapter around ROSS 2.3.x; numerical arrays only (rpm in, rpm out; `wd` rows = speeds).
- `ross_compat.py`: the only module allowed to import Plotly; imports ROSS and restores Plotly global state (ADR-0001 amendment).
- `adapters/gmsh_adapter.py`, `adapters/skfem_adapter.py`: optional-engine adapters with validated, SI-suffixed inputs. `skfem_adapter` returns `ModalResult` (frequencies and normalised vertex mode shapes) for the box cantilever (ADR-0002) and for any tet mesh with a rigidly clamped bore (ADR-0003). `gmsh_adapter.tet_radius_ratio` reports mesh quality.
- `gui.py`: composition root and presentation. It must not own equations. Each view shows its truth label in the side panel, the figure/3D overlay, and the log. Labels update only after a job succeeds. Hangul plot text uses a per-artist Korean font when one is installed, falls back to English otherwise, and never changes global rcParams. The VTK overlay uses the same Korean font through `font_file` (approved 2026-12-17) and falls back to ASCII without it. Overlay strings must go through `vtk_overlay_text`: VTK sends text containing `|` or `$` to its MathText backend, which ignores `font_file` and draws Hangul as boxes.
- 3D view: disk geometry and mesh size are GUI inputs in mm, converted to SI and validated by `AnnularDiskGeometry`. Mode shapes are drawn warped and coloured by normalised displacement magnitude. The peak is drawn as 8 % of the part size, and the overlay states that the scale is arbitrary. Switching modes redraws from the stored result without recomputing. Each redraw clears the scene first, and closing the window releases the VTK render window.
- Future `adapters/cwru_reader.py` isolates the optional CWRU importer.

## Job execution (GUI)
- ROSS, Gmsh and scikit-fem jobs run on a dedicated `QThreadPool` with one thread. Only one job runs at a time; other requests are refused and logged.
- The worker only computes. Rendering (Matplotlib, VTK) and label updates happen on the UI thread when the result arrives through a queued signal.
- Errors are reported in a dialog and in the log. A failed job keeps the previous view and label.
- **Cancellation = discard** (approved 2026-12-17; see specification). The engines expose no interruption point, so a cancelled job keeps running until the library call returns; its result or error is then discarded and logged. Job buttons stay disabled until the worker returns, which also prevents two concurrent Gmsh sessions. Closing the window waits for the worker.
- Progress is indeterminate (busy bar), because the engines report no progress.
- Hard pre-emption would need a worker process that can be terminated. It is not implemented: the cost is about 24 s of ROSS import per process, plus result pickling.

## Known architectural debt
- Cancellation cannot pre-empt a running engine call (see Job execution).
- Plotly 7 compatibility guard (in `ross_compat.py`) temporarily patches template registration while importing ROSS and restores it afterwards. Replace with a supported dependency combination or upstream fix; never broaden the patch.

## Decision records
See `docs/adr/` (0001 ROSS rendering, 0002 P2 tetrahedra, 0003 Gmsh disk modal). Add an ADR for dependency changes or changes to physics assumptions.

## Verification gate
`python tools/harness.py` runs compile, pytest (`-rs`), skipped-test reporting, and the dependency boundary. In CI, `HARNESS_REQUIRE_NO_SKIPS=1` turns any skipped test into a failure, so a PASS cannot hide missing gmsh, scikit-fem, ROSS, PyVistaQt or the Korean font.
