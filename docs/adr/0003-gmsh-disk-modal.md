# ADR-0003: Modal analysis on the Gmsh annular-disk mesh with a rigidly clamped bore
Status: Accepted. Approved by the project owner on 2026-12-17 (PyVista plan stage C; physical assumption change; AGENTS.md "Human" role).
Date: 2026-12-17

## Context
The 3D tab showed only the Gmsh mesh of the proxy annular disk. FEM ran on a separate structured box (ADR-0002), so the geometry in the 3D view had no computed physics. The plan approved on 2026-12-17 adds modal analysis on the Gmsh mesh itself, with mode shapes shown in the 3D view.

## Decision
- `bore_clamped_modes(points_m, tetrahedra, bore_radius_m, material, n_modes, element_order=2)` in `adapters/skfem_adapter.py`. It solves on the Gmsh linear-tet mesh with P2 fields (ADR-0002).
- **Support assumption:** every displacement DOF at radius ≤ `bore_radius_m · (1 + 1e-6)` from the z axis is fixed, so the bore is treated as **rigidly clamped**. A real shaft or bearing fit is compliant, so the computed frequencies are an upper bound with respect to the support.
- Geometry stays straight-sided (linear tetrahedra), so curved faces are faceted at the mesh size.
- Mode shapes are returned at the mesh vertices and normalised to a peak magnitude of 1, with a deterministic sign. ARPACK starts from a seeded vector (seed 42), so results are bitwise reproducible.
- The GUI default element size is 6 mm (about 11 s on the development machine). Sizes below 4 mm show a warning that the run may take tens of seconds.
- Provenance is `BORE_MODAL_PROVENANCE`: COMPUTED, "proxy annular disk, bore clamped rigid, nominal material".

## Evidence (scikit-fem 12.0.2, gmsh 4.15.2, `tests/test_skfem_modes.py`)
The reference is a Kirchhoff annular plate, clamped at the inner edge and free at the outer edge. Its Bessel-function characteristic equation is solved in the test from first principles (Leissa, NASA SP-160, 1969, ch. 2). Geometry: a = 60 mm, b = 17 mm, aluminium E = 69 GPa, ν = 0.33, ρ = 2700 kg/m³.

Thin plate, h = 2 mm (h/(a−b) = 0.047):

| mode (n, multiplicity) | Kirchhoff [Hz] | FEM 8 mm | FEM 6 mm | FEM 4 mm |
|---|---|---|---|---|
| n = 1 (pair) | 850.9 | 872.2 | 863.2 | 855.5 |
| n = 0 | 874.9 | 894.0 | 886.5 | 880.2 |
| n = 2 (pair) | 1032.8 | 1054.2 | 1042.0 | 1033.4 |
| n = 3 (pair) | 1764.6 | 1777.1 | 1767.4 | 1758.1 |

The FEM converges toward the analytical values; at 6 mm the worst error is +1.5 %. The tests assert agreement within 2.5 % at 6 mm and convergence from above.

GUI default thick disk, h = 12 mm (h/(a−b) = 0.28), first mode (n = 1 pair):

| element size | 12 mm | 8 mm | 6 mm | 5 mm | 4 mm |
|---|---|---|---|---|---|
| f₁ [Hz] | 4637 | 4619 | 4571 | 4563 | 4556 |

Kirchhoff gives 5106 Hz. The 3D result is about 10 % lower, as expected: thin-plate theory ignores shear deformation and rotary inertia. The 6 mm default is within 0.4 % of the 4 mm result.

## Consequences
- The 3D tab shows COMPUTED mode shapes of the proxy disk, with a mode selector. The overlay states that the amplitude is arbitrary (peak drawn as 8 % of the part size).
- Results are **not** validated against any motor part. Geometry is a proxy and the material is nominal.

## Not covered
- Compliant shaft fits and bearing stiffness.
- Prestress and spin softening.
- Curved (second-order) geometry.
- MAC-based mode tracking.
- STEP geometry (backlog).
