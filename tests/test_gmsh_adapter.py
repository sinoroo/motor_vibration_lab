import math

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

from motor_vibration_lab.adapters.gmsh_adapter import (  # noqa: E402
    AnnularDiskGeometry,
    mesh_annular_disk,
    tet_radius_ratio,
)


def _tet_volumes_m3(points_m, tets):
    a, b, c, d = (points_m[tets[:, i]] for i in range(4))
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6.0


def test_mesh_is_shape_consistent_and_volume_matches_analytic():
    geom = AnnularDiskGeometry(outer_radius_m=0.06, inner_radius_m=0.017, thickness_m=0.012)
    mesh = mesh_annular_disk(geom, max_element_size_m=0.012)
    assert mesh.points_m.ndim == 2 and mesh.points_m.shape[1] == 3
    assert mesh.tetrahedra.ndim == 2 and mesh.tetrahedra.shape[1] == 4
    assert np.isfinite(mesh.points_m).all()
    assert mesh.tetrahedra.min() >= 0 and mesh.tetrahedra.max() < len(mesh.points_m)
    # Annulus volume pi (R^2 - r^2) t; tolerance covers faceting of curved faces.
    expected_m3 = math.pi * (0.06**2 - 0.017**2) * 0.012
    assert np.abs(_tet_volumes_m3(mesh.points_m, mesh.tetrahedra)).sum() == pytest.approx(expected_m3, rel=0.01)


def test_gmsh_is_finalized_when_meshing_fails(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("injected meshing failure")

    monkeypatch.setattr(gmsh.model.mesh, "generate", boom)
    with pytest.raises(RuntimeError, match="injected meshing failure"):
        mesh_annular_disk(AnnularDiskGeometry())
    assert not gmsh.isInitialized()


def test_refuses_to_share_an_already_initialized_gmsh_session():
    gmsh.initialize(interruptible=False)
    try:
        with pytest.raises(RuntimeError, match="already initialized"):
            mesh_annular_disk(AnnularDiskGeometry())
    finally:
        gmsh.finalize()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(outer_radius_m=0.0), "outer_radius_m"),
        (dict(inner_radius_m=-0.001), "inner_radius_m"),
        (dict(inner_radius_m=0.06, outer_radius_m=0.06), "inner_radius_m must be smaller"),
        (dict(thickness_m=float("nan")), "thickness_m"),
    ],
)
def test_invalid_geometry_fails_with_specific_message(kwargs, message):
    with pytest.raises(ValueError, match=message):
        AnnularDiskGeometry(**kwargs)


def test_invalid_element_size_fails():
    with pytest.raises(ValueError, match="max_element_size_m"):
        mesh_annular_disk(AnnularDiskGeometry(), max_element_size_m=0.0)


# --- mesh quality: radius ratio 3 r_in / R_circ (Shewchuk 2002) -----------------
REGULAR_TET_M = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)


def test_radius_ratio_is_one_for_a_regular_tetrahedron_and_scale_invariant():
    tets = np.array([[0, 1, 2, 3]])
    assert tet_radius_ratio(REGULAR_TET_M, tets)[0] == pytest.approx(1.0, abs=1e-12)
    assert tet_radius_ratio(REGULAR_TET_M * 1e-3 + 5.0, tets)[0] == pytest.approx(1.0, abs=1e-9)


def test_radius_ratio_goes_to_zero_for_a_flat_sliver():
    flat = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1e-9]], dtype=float)
    q = tet_radius_ratio(flat, np.array([[0, 1, 2, 3]]))
    assert q.shape == (1,) and 0.0 <= q[0] < 1e-6


def test_radius_ratio_of_a_degenerate_tet_is_zero_not_nan():
    collinear = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=float)
    assert tet_radius_ratio(collinear, np.array([[0, 1, 2, 3]]))[0] == 0.0


def test_default_disk_mesh_has_no_degenerate_elements():
    mesh = mesh_annular_disk(AnnularDiskGeometry(), max_element_size_m=0.012)
    q = tet_radius_ratio(mesh.points_m, mesh.tetrahedra)
    assert q.shape == (len(mesh.tetrahedra),) and np.isfinite(q).all()
    assert q.min() > 0.1 and q.max() <= 1.0 + 1e-12
