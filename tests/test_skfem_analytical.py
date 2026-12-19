"""Golden analytical cases for the scikit-fem modal adapter (backlog P2: verification).

References
- Euler-Bernoulli clamped-free beam: f_n = (beta_n L)^2 / (2 pi L^2) * sqrt(E I / (rho A)),
  beta_1 L = 1.87510407, beta_2 L = 4.69409113 (Blevins, "Formulas for Natural
  Frequency and Mode Shape", 1979, Table 8-1).
- Kirchhoff square cantilever plate (CFFF, a/b = 1): omega_1 = 3.492 / a^2 * sqrt(D / (rho h)),
  D = E h^3 / (12 (1 - nu^2)) (Leissa, "Vibration of Plates", NASA SP-160, 1969, Table 4.53).

Domain assumptions and tolerances
- Beam case uses L/h = 20 so shear deformation and rotary inertia are small; the 3-D
  solution may differ from Euler-Bernoulli by < 1 % for mode 1 and < 2 % for mode 2
  (shear/rotary inertia lower the second mode).
- Plate case is moderately thick (h/a = 0.1), where Kirchhoff theory slightly over-predicts;
  3 % tolerance covers this and the nu dependence of the tabulated coefficient.
- Deterministic: structured meshes, no randomness.
"""
import math

import numpy as np
import pytest

pytest.importorskip("skfem")

from motor_vibration_lab.adapters.skfem_adapter import (  # noqa: E402
    BoxCantilever,
    IsotropicMaterial,
    cantilever_modes_hz,
)

ALUMINIUM = IsotropicMaterial(youngs_modulus_pa=69e9, poisson_ratio=0.33, density_kg_m3=2700.0)
BEAM_LENGTH_M, BEAM_SIDE_M = 0.2, 0.01
BETA_L = (1.87510407, 4.69409113)


def euler_bernoulli_cantilever_hz(mode_index: int) -> float:
    area_m2 = BEAM_SIDE_M**2
    inertia_m4 = BEAM_SIDE_M**4 / 12.0
    root = math.sqrt(ALUMINIUM.youngs_modulus_pa * inertia_m4 / (ALUMINIUM.density_kg_m3 * area_m2))
    return BETA_L[mode_index] ** 2 / (2.0 * math.pi * BEAM_LENGTH_M**2) * root


def beam(nodes_x: int, nodes_yz: int) -> BoxCantilever:
    return BoxCantilever(BEAM_LENGTH_M, BEAM_SIDE_M, BEAM_SIDE_M, nodes_x, nodes_yz, nodes_yz)


def test_reference_value_is_what_the_formula_says():
    # Guards against a silent edit of constants: 204.16 Hz for this aluminium beam.
    assert euler_bernoulli_cantilever_hz(0) == pytest.approx(204.16, abs=0.01)


def test_p2_beam_matches_euler_bernoulli_first_two_bending_frequencies():
    hz = cantilever_modes_hz(beam(21, 3), ALUMINIUM, n_modes=4)
    f1, f2 = euler_bernoulli_cantilever_hz(0), euler_bernoulli_cantilever_hz(1)
    # Square section: bending in y and z are a degenerate pair for each mode.
    assert hz[0] == pytest.approx(f1, rel=0.01) and hz[1] == pytest.approx(f1, rel=0.01)
    assert hz[2] == pytest.approx(f2, rel=0.02) and hz[3] == pytest.approx(f2, rel=0.02)


def test_p2_converges_monotonically_from_above_under_refinement():
    f1 = euler_bernoulli_cantilever_hz(0)
    errors = [cantilever_modes_hz(beam(nx, nyz), ALUMINIUM, n_modes=1)[0] / f1 - 1.0 for nx, nyz in ((6, 2), (11, 2), (21, 3))]
    assert all(e > 0 for e in errors), errors  # conforming displacement FEM is stiff
    assert errors[0] > errors[1] > errors[2], errors
    assert errors[-1] < 0.01


def test_p1_shear_locks_and_overestimates_bending_frequency():
    """Documents why P2 is the default (ADR-0002): P1 is > 30 % stiff on the same mesh."""
    f1 = euler_bernoulli_cantilever_hz(0)
    p1 = cantilever_modes_hz(beam(21, 3), ALUMINIUM, n_modes=1, element_order=1)[0]
    assert p1 / f1 - 1.0 > 0.30


def test_gui_default_plate_matches_kirchhoff_cantilever_plate():
    """Regression: the GUI's P1 plate reported ~1356 Hz for a ~716 Hz first mode."""
    geom = BoxCantilever()  # exactly what the GUI uses
    a_m, h_m, nu = geom.length_m, geom.thickness_m, ALUMINIUM.poisson_ratio
    assert geom.width_m == a_m  # Leissa coefficient below is for a square plate
    rigidity_n_m = ALUMINIUM.youngs_modulus_pa * h_m**3 / (12.0 * (1.0 - nu**2))
    kirchhoff_hz = 3.492 / a_m**2 * math.sqrt(rigidity_n_m / (ALUMINIUM.density_kg_m3 * h_m)) / (2.0 * math.pi)

    hz = cantilever_modes_hz(geom, ALUMINIUM, n_modes=6)
    assert np.isfinite(hz).all() and hz.shape == (6,)
    assert hz[0] == pytest.approx(kirchhoff_hz, rel=0.03)
