"""Gmsh adapter: tetrahedral meshing of a proxy annular-disk geometry.

Truth label: the geometry is a *synthetic proxy* (simple annulus standing in
for an end bell), not validated CAD. Units: SI (m).

Design notes
- No files are written: nodes/elements are read from the Gmsh API directly,
  which avoids meshio cell-set conversion issues and temp-file collisions.
- Gmsh keeps process-global state. ``gmsh.finalize()`` is guaranteed by
  ``try/finally`` and an already-initialized session is never shared.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..provenance import Provenance, TruthLabel

MESH_PROVENANCE = Provenance(
    TruthLabel.COMPUTED,
    "Gmsh tetra mesh of a proxy annular disk - not validated CAD",
    "가상 환형 디스크의 Gmsh 사면체 메쉬 - 검증된 CAD 아님",
)

_GMSH_TETRA_4 = 4  # Gmsh element type id for the 4-node tetrahedron.


def _require_positive_finite(name: str, value: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")


@dataclass(frozen=True)
class AnnularDiskGeometry:
    """Flat annulus centred on the z axis, spanning z in [0, thickness_m]."""

    outer_radius_m: float = 0.06
    inner_radius_m: float = 0.017
    thickness_m: float = 0.012

    def __post_init__(self) -> None:
        _require_positive_finite("outer_radius_m", self.outer_radius_m)
        _require_positive_finite("inner_radius_m", self.inner_radius_m)
        _require_positive_finite("thickness_m", self.thickness_m)
        if self.inner_radius_m >= self.outer_radius_m:
            raise ValueError(
                "inner_radius_m must be smaller than outer_radius_m "
                f"(got {self.inner_radius_m!r} >= {self.outer_radius_m!r})"
            )


@dataclass(frozen=True)
class TetMesh:
    """Linear tetrahedral mesh.

    points_m: (n_points, 3) float coordinates in metres.
    tetrahedra: (n_cells, 4) int zero-based indices into ``points_m``.
    """

    points_m: np.ndarray
    tetrahedra: np.ndarray


def mesh_annular_disk(geometry: AnnularDiskGeometry, max_element_size_m: float = 0.012) -> TetMesh:
    """Mesh ``geometry`` with linear tetrahedra using the Gmsh OCC kernel."""
    _require_positive_finite("max_element_size_m", max_element_size_m)
    import gmsh  # optional dependency, imported lazily

    if gmsh.isInitialized():
        raise RuntimeError(
            "gmsh is already initialized by another caller; refusing to share its global session"
        )
    # interruptible=False: do not install a SIGINT handler (required off the main thread).
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("annular_disk_proxy")
        t = geometry.thickness_m
        outer = gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, t, geometry.outer_radius_m)
        # Tool overshoots both faces so the boolean cut yields a clean through-hole.
        inner = gmsh.model.occ.addCylinder(0, 0, -t, 0, 0, 3 * t, geometry.inner_radius_m)
        gmsh.model.occ.cut([(3, outer)], [(3, inner)])
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(max_element_size_m))
        gmsh.model.mesh.generate(3)
        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        _, element_node_tags = gmsh.model.mesh.getElementsByType(_GMSH_TETRA_4)
    finally:
        gmsh.finalize()

    tags = np.asarray(node_tags, dtype=np.int64)
    points_m = np.asarray(coords, dtype=float).reshape(-1, 3)
    lookup = np.full(int(tags.max()) + 1 if tags.size else 1, -1, dtype=np.int64)
    lookup[tags] = np.arange(tags.size)
    tetrahedra = lookup[np.asarray(element_node_tags, dtype=np.int64).reshape(-1, 4)]
    if tetrahedra.size == 0 or (tetrahedra < 0).any() or not np.isfinite(points_m).all():
        raise RuntimeError("Gmsh produced an empty or inconsistent tetrahedral mesh")
    return TetMesh(points_m=points_m, tetrahedra=tetrahedra)


def tet_radius_ratio(points_m: np.ndarray, tetrahedra: np.ndarray) -> np.ndarray:
    """Radius-ratio quality 3 r_in / R_circ per tetrahedron, shape (n_cells,), dimensionless.

    1 for the regular tetrahedron, -> 0 for slivers; degenerate (zero-volume) cells give 0.
    Scale and translation invariant. Reference: J. R. Shewchuk, "What is a good linear
    finite element?", 2002 (radius ratio). r_in = 3 V / (sum of face areas) and
    R_circ = |a^2 (b x c) + b^2 (c x a) + c^2 (a x b)| / (12 V) with a, b, c the edge
    vectors from the first vertex.
    """
    p = np.asarray(points_m, dtype=float)
    t = np.asarray(tetrahedra, dtype=np.int64)
    p0 = p[t[:, 0]]
    a, b, c = p[t[:, 1]] - p0, p[t[:, 2]] - p0, p[t[:, 3]] - p0
    bxc, cxa, axb = np.cross(b, c), np.cross(c, a), np.cross(a, b)
    six_volume = np.abs(np.einsum("ij,ij->i", a, bxc))
    faces = (
        np.linalg.norm(axb, axis=1)
        + np.linalg.norm(bxc, axis=1)
        + np.linalg.norm(cxa, axis=1)
        + np.linalg.norm(np.cross(b - a, c - a), axis=1)
    ) / 2.0
    numerator = np.linalg.norm(
        (a * a).sum(1)[:, None] * bxc + (b * b).sum(1)[:, None] * cxa + (c * c).sum(1)[:, None] * axb, axis=1
    )
    # 3 r_in / R = 3 (V / (A / 3)) / (num / (12 V)) = 108 V^2 / (A num) = 3 (6V)^2 / (A num)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = 3.0 * six_volume**2 / (faces * numerator)
    return np.where(np.isfinite(q) & (six_volume > 0), q, 0.0)
