# Product and verification specification

## Scope
Desktop research workbench combining bearing kinematics, synthetic vibration generation, ROSS rotor calculations, scikit-fem modal analysis, Gmsh meshing, PyVista visualization, and CSV analysis.

## Truth labels
- **Synthetic**: generated waveforms and default geometry.
- **Computed**: ROSS/scikit-fem/Gmsh outputs from declared inputs.
- **Measured**: only user-imported sensor data with provenance metadata.
No output may cross labels implicitly.

## Acceptance criteria
- Bearing frequencies scale linearly with shaft speed and satisfy BPFI > BPFO > 1X for the bundled geometry.
- A fixed seed produces byte-equivalent signal arrays on the same NumPy major version.
- Spectrum frequency bins and amplitudes are finite; dominant 1X is within one FFT bin in the normal synthetic case.
- Campbell adapter never calls ROSS plotting methods and returns RPM plus a 2-D finite frequency matrix.
- Invalid geometry, nonpositive sampling rate/duration, and nonmonotonic timestamps fail with specific messages.
- `synth()` rejects unknown fault labels and nonpositive shaft speed with `ValueError`; it never silently falls back to a healthy signal. (Public API change, approved 2026-12-17.)
- Modal results include vertex mode shapes normalised to a peak of 1. The 3D view states that the shape amplitude is arbitrary. Disk modal analysis on the Gmsh mesh assumes a rigidly clamped bore (ADR-0003, approved 2026-12-17). For a thin annular plate it matches Kirchhoff theory within 2.5 % at the 6 mm element size.
- 3D overlays show the truth label in Korean when a Korean font is installed, and in ASCII otherwise.
- GUI remains responsive during ROSS/FEM/meshing jobs; cancellation and error reporting are required before release 1.0.
  - Cancellation semantics (approved 2026-12-17): **cancel = discard**. A running engine call is not pre-empted. Its result or error is discarded, the previous view and truth label are kept, and no new job starts until the worker returns.

## Out of scope for current release
Absolute vibration calibration, automatic fault diagnosis, nonlinear looseness/misalignment, safety decisions, CAD-valid motor digital twin, and unattended CWRU download.
