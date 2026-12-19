# ADR-0002: Quadratic tetrahedra (P2) for scikit-fem modal analysis
Status: Accepted. Approved by the project owner on 2026-12-17 (physical/numerical assumption change; AGENTS.md "Human" role).
Date: 2026-12-17

## Context
The GUI modal view used linear tetrahedra (P1) on a 8×8×3 structured mesh of a 120 × 120 × 12 mm aluminium plate clamped on one edge. It also crashed, because it paired a vector basis with a scalar mass form. Linear tetrahedra cannot represent the linear bending-strain field through the thickness. They therefore **shear-lock** in bending-dominated thin parts and over-predict natural frequencies.

## Evidence (scikit-fem 12.0.2, `tests/test_skfem_analytical.py`)
Euler–Bernoulli cantilever, aluminium, L = 200 mm, 10 × 10 mm section (L/h = 20), f₁ = 204.16 Hz:

| mesh nodes (x, y, z) | P1 f₁ error | P2 f₁ error |
|---|---|---|
| 6, 2, 2   | +344 % | +3.5 % |
| 11, 2, 2  | +166 % | +1.6 % |
| 21, 3, 3  | +61 %  | +0.51 % |
| 41, 3, 3  | +32 %  | +0.24 % |

GUI plate (Leissa CFFF square plate, λ₁ = 3.492 → about 716 Hz Kirchhoff): P1 = 1356 Hz, P2 = 712 Hz. A refined P2 mesh (15 × 15 × 3) gives 706 Hz, a 0.8 % change.

## Decision
- `cantilever_modes_hz` defaults to `element_order=2` (P2). P1 remains available, but only for convergence studies.
- The GUI uses the default.
- Mass is assembled with an explicit vector form `dot(u, v)`, multiplied by density.

## Consequences
- About 10× the DOF of P1 on the same mesh. The GUI plate solves in about 0.9 s, which is acceptable but still runs on the UI thread (backlog P1).
- Regression tests fix the analytical agreement: beam modes 1–2 within 1 % / 2 %, monotone convergence from above, P1 locking > 30 %, and GUI plate within 3 % of Kirchhoff.
- Results remain **COMPUTED from proxy geometry with nominal material**. They are not validated against any motor part.

## Not covered
- MAC-based mode tracking.
- Unstructured (Gmsh) meshes in FEM. *(Now covered by ADR-0003.)*
- Damping and prestress.
- Plate modes above the first against a reference.
