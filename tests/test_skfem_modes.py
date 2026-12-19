"""Mode shapes and Gmsh-disk modal analysis (ADR-0003).

Reference for the disk: Kirchhoff thin-plate theory, annular plate clamped on the inner
edge and free on the outer edge. The characteristic equation is solved here from first
principles with Bessel functions, w = [A J_n + B Y_n + C I_n + D K_n](k r) cos(n theta),
k^4 = rho h omega^2 / D (Leissa, "Vibration of Plates", NASA SP-160, 1969, ch. 2).
Boundary conditions: w = dw/dr = 0 at r = b; M_r = V_r = 0 at r = a.

Domain assumptions and tolerances
- Thin case h / (a - b) = 0.047: Kirchhoff and 3-D elasticity differ by well under 1 %;
  the 2.5 % tolerance at 6 mm element size covers discretisation (measured +1.5 % worst).
- Thick GUI default h / (a - b) = 0.28: Kirchhoff ignores shear and rotary inertia and
  must over-predict; the 3-D result is required to be lower by more than 5 %.
- Deterministic: Gmsh meshing with fixed options, no randomness.
"""
import math

import numpy as np
import pytest

pytest.importorskip("skfem")
pytest.importorskip("gmsh")

from scipy import optimize, special  # noqa: E402

from motor_vibration_lab.adapters.gmsh_adapter import AnnularDiskGeometry, mesh_annular_disk  # noqa: E402
from motor_vibration_lab.adapters.skfem_adapter import (  # noqa: E402
    BORE_MODAL_PROVENANCE,
    BoxCantilever,
    IsotropicMaterial,
    ModalResult,
    bore_clamped_modes,
    cantilever_modes,
    cantilever_modes_hz,
)
from motor_vibration_lab.provenance import TruthLabel  # noqa: E402

ALUMINIUM = IsotropicMaterial(youngs_modulus_pa=69e9, poisson_ratio=0.33, density_kg_m3=2700.0)
OUTER_M, BORE_M = 0.06, 0.017


def kirchhoff_clamped_free_annulus_hz(outer_m, bore_m, thickness_m, n, count):
    nu = ALUMINIUM.poisson_ratio
    rigidity = ALUMINIUM.youngs_modulus_pa * thickness_m**3 / (12.0 * (1.0 - nu**2))
    # (function, derivative, sign of laplacian eigenvalue: lap F = sign * k^2 F)
    funcs = [(special.jv, special.jvp, -1), (special.yv, special.yvp, -1), (special.iv, special.ivp, 1), (special.kv, special.kvp, 1)]
    a, b = outer_m, bore_m

    def det(k):
        k = np.atleast_1d(k)[:, None]
        m = np.empty((k.shape[0], 4, 4))
        for j, (f, fp, s) in enumerate(funcs):
            fa, fpa, fppa = f(n, k * a), fp(n, k * a), fp(n, k * a, 2)
            m[:, 0, j] = f(n, k * b)[:, 0]
            m[:, 1, j] = (k * fp(n, k * b))[:, 0]
            m[:, 2, j] = (k**2 * fppa + nu * (k * fpa / a - n**2 * fa / a**2))[:, 0]
            m[:, 3, j] = (s * k**3 * fpa - (1.0 - nu) * n**2 / a**2 * (k * fpa - fa / a))[:, 0]
        m /= np.abs(m).max(axis=1, keepdims=True)  # column scaling: same roots, better conditioning
        return np.linalg.det(m)

    ks = np.linspace(0.3, 20.0, 6000) / a
    values = det(ks)
    roots = []
    for i in np.nonzero(np.sign(values[:-1]) != np.sign(values[1:]))[0][:count]:
        roots.append(optimize.brentq(lambda k: det(k)[0], ks[i], ks[i + 1], xtol=1e-14))
    return [k**2 * math.sqrt(rigidity / (ALUMINIUM.density_kg_m3 * thickness_m)) / (2.0 * math.pi) for k in roots]


def disk_modes(thickness_m, element_size_m, n_modes):
    geom = AnnularDiskGeometry(OUTER_M, BORE_M, thickness_m)
    mesh = mesh_annular_disk(geom, max_element_size_m=element_size_m)
    return bore_clamped_modes(mesh.points_m, mesh.tetrahedra, BORE_M, ALUMINIUM, n_modes=n_modes)


@pytest.fixture(scope="module")
def thin_disk_6mm():
    return disk_modes(0.002, 0.006, 7)


# --- shared ModalResult contract ---------------------------------------------
def _assert_modal_result_contract(result, n_modes):
    assert isinstance(result, ModalResult)
    n_points = result.points_m.shape[0]
    assert result.frequencies_hz.shape == (n_modes,)
    assert result.points_m.shape == (n_points, 3)
    assert result.tetrahedra.ndim == 2 and result.tetrahedra.shape[1] == 4
    assert result.mode_shapes.shape == (n_modes, n_points, 3)
    assert np.isfinite(result.frequencies_hz).all() and np.isfinite(result.mode_shapes).all()
    assert np.all(np.diff(result.frequencies_hz) >= 0)
    peak = np.linalg.norm(result.mode_shapes, axis=2).max(axis=1)
    np.testing.assert_allclose(peak, 1.0, rtol=1e-12)  # normalised: arbitrary physical scale


def test_cantilever_modes_returns_shapes_consistent_with_frequencies():
    result = cantilever_modes(BoxCantilever(), ALUMINIUM, n_modes=4)
    _assert_modal_result_contract(result, 4)
    np.testing.assert_allclose(result.frequencies_hz, cantilever_modes_hz(BoxCantilever(), ALUMINIUM, n_modes=4))
    clamped = np.isclose(result.points_m[:, 0], 0.0)
    assert clamped.any() and np.abs(result.mode_shapes[:, clamped, :]).max() == 0.0


def test_cantilever_first_mode_is_out_of_plane_bending():
    result = cantilever_modes(BoxCantilever(), ALUMINIUM, n_modes=1)
    shape = result.mode_shapes[0]
    tip = np.argmax(np.linalg.norm(shape, axis=1))
    assert result.points_m[tip, 0] == pytest.approx(BoxCantilever().length_m)  # free edge moves most
    assert abs(shape[tip, 2]) > 0.9  # displacement mostly along the thickness (z)


def test_mode_shape_sign_is_deterministic():
    a = cantilever_modes(BoxCantilever(), ALUMINIUM, n_modes=2)
    b = cantilever_modes(BoxCantilever(), ALUMINIUM, n_modes=2)
    np.testing.assert_array_equal(a.mode_shapes, b.mode_shapes)
    for shape in a.mode_shapes:
        flat = shape.ravel()
        assert flat[np.argmax(np.abs(flat))] > 0


# --- Gmsh disk, bore clamped -------------------------------------------------
def test_reference_value_is_what_the_formula_says():
    # Guards the Bessel reference: n = 1 is the fundamental for this b / a.
    assert kirchhoff_clamped_free_annulus_hz(OUTER_M, BORE_M, 0.002, 1, 1)[0] == pytest.approx(850.9, abs=0.1)


def test_thin_disk_matches_kirchhoff_annular_plate(thin_disk_6mm):
    _assert_modal_result_contract(thin_disk_6mm, 7)
    k = {n: kirchhoff_clamped_free_annulus_hz(OUTER_M, BORE_M, 0.002, n, 1)[0] for n in range(4)}
    # n >= 1 modes are degenerate pairs (cos / sin), n = 0 is single.
    expected = np.sort([k[1], k[1], k[0], k[2], k[2], k[3], k[3]])
    np.testing.assert_allclose(thin_disk_6mm.frequencies_hz, expected, rtol=0.025)


def test_thin_disk_converges_from_above(thin_disk_6mm):
    coarse = disk_modes(0.002, 0.008, 1).frequencies_hz[0]
    fine = thin_disk_6mm.frequencies_hz[0]
    reference = kirchhoff_clamped_free_annulus_hz(OUTER_M, BORE_M, 0.002, 1, 1)[0]
    assert coarse > fine > reference


def test_bore_nodes_are_clamped_and_outer_rim_moves(thin_disk_6mm):
    r = np.hypot(thin_disk_6mm.points_m[:, 0], thin_disk_6mm.points_m[:, 1])
    on_bore = r <= BORE_M * (1 + 1e-6)
    assert on_bore.sum() > 10
    assert np.abs(thin_disk_6mm.mode_shapes[:, on_bore, :]).max() == 0.0
    rim = r >= OUTER_M * (1 - 1e-6)
    assert np.linalg.norm(thin_disk_6mm.mode_shapes[0][rim], axis=1).max() > 0.5


def test_thick_gui_disk_is_below_kirchhoff_because_of_shear():
    result = disk_modes(0.012, 0.012, 2)
    f_pair = result.frequencies_hz
    assert f_pair[1] / f_pair[0] - 1.0 < 0.005  # first mode is a degenerate n = 1 pair
    kirchhoff = kirchhoff_clamped_free_annulus_hz(OUTER_M, BORE_M, 0.012, 1, 1)[0]
    assert f_pair[0] < 0.95 * kirchhoff


def test_bore_modal_provenance_is_computed_and_states_assumptions():
    assert BORE_MODAL_PROVENANCE.label is TruthLabel.COMPUTED
    text = BORE_MODAL_PROVENANCE.description_en.lower()
    assert "proxy" in text and "bore" in text and "clamped" in text


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(bore_radius_m=0.0), "bore_radius_m"),
        (dict(bore_radius_m=0.001), "no mesh nodes on the bore"),
        (dict(points_m=np.zeros((4, 2))), "points_m"),
        (dict(tetrahedra=np.array([[0, 1, 2, 99]])), "tetrahedra"),
        (dict(n_modes=0), "n_modes"),
    ],
)
def test_bore_clamped_modes_rejects_invalid_inputs(kwargs, message):
    points = np.array([[0.01, 0, 0], [0.02, 0, 0], [0.01, 0.01, 0], [0.01, 0, 0.01]], dtype=float)
    args = dict(points_m=points, tetrahedra=np.array([[0, 1, 2, 3]]), bore_radius_m=0.01, material=ALUMINIUM, n_modes=1)
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        bore_clamped_modes(**args)
