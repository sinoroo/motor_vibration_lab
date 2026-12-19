"""scikit-fem adapter: undamped modal analysis (frequencies and mode shapes).

Two models:
- ``cantilever_modes``: structured box clamped on x = 0 (ADR-0002).
- ``bore_clamped_modes``: any linear-tetra mesh (e.g. the Gmsh annular disk) with a
  rigidly clamped bore (ADR-0003).

Truth label: results are *computed* from declared inputs; the default geometries are
proxies, not validated motor parts. Units: SI (m, Pa, kg/m^3, Hz). Mode shapes are
dimensionless (arbitrary amplitude, normalised to a peak of 1).

Assumptions
- Linear isotropic elasticity, small displacements, no damping, no prestress.
- Clamped DOFs are fully fixed; all other surfaces are free.
- Quadratic tetrahedra (P2) by default. Linear tetrahedra (P1) shear-lock in
  bending of thin parts and overestimate frequencies (see ADR-0002;
  verified against analytical cases in tests/test_skfem_analytical.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..provenance import Provenance, TruthLabel

MODAL_PROVENANCE = Provenance(
    TruthLabel.COMPUTED,
    "scikit-fem natural frequencies of a proxy clamped box with nominal material properties",
    "가상 외팔 박스의 scikit-fem 고유진동수 (공칭 물성)",
)

BORE_MODAL_PROVENANCE = Provenance(
    TruthLabel.COMPUTED,
    "scikit-fem modes of a proxy annular disk, bore clamped rigid, nominal material",
    "가상 환형 디스크의 scikit-fem 모드 (내경 강체 고정, 공칭 물성)",
)

# Nodes within bore_radius * (1 + tol) of the z axis are clamped (absorbs Gmsh round-off).
_BORE_RELATIVE_TOLERANCE = 1e-6
_ARPACK_SEED = 42


def _require_positive_finite(name: str, value: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")


def _require_int_at_least(name: str, value: int, minimum: int) -> None:
    if not (isinstance(value, int) and not isinstance(value, bool) and value >= minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class IsotropicMaterial:
    youngs_modulus_pa: float
    poisson_ratio: float
    density_kg_m3: float

    def __post_init__(self) -> None:
        _require_positive_finite("youngs_modulus_pa", self.youngs_modulus_pa)
        nu = self.poisson_ratio
        if not (isinstance(nu, (int, float)) and math.isfinite(nu) and -1.0 < nu < 0.5):
            raise ValueError(f"poisson_ratio must be in the open interval (-1, 0.5), got {nu!r}")
        _require_positive_finite("density_kg_m3", self.density_kg_m3)


@dataclass(frozen=True)
class BoxCantilever:
    """Rectangular box clamped on x = 0; mesh is a structured tensor grid."""

    length_m: float = 0.12  # along x (clamped at x = 0)
    width_m: float = 0.12  # along y
    thickness_m: float = 0.012  # along z
    nodes_x: int = 8
    nodes_y: int = 8
    nodes_z: int = 3

    def __post_init__(self) -> None:
        for name in ("length_m", "width_m", "thickness_m"):
            _require_positive_finite(name, getattr(self, name))
        for name in ("nodes_x", "nodes_y", "nodes_z"):
            _require_int_at_least(name, getattr(self, name), 2)


def cantilever_modes_hz(
    geometry: BoxCantilever,
    material: IsotropicMaterial,
    n_modes: int = 6,
    element_order: int = 2,
) -> np.ndarray:
    """Return the lowest ``n_modes`` natural frequencies [Hz], ascending, shape (n_modes,)."""
    return cantilever_modes(geometry, material, n_modes, element_order).frequencies_hz


def cantilever_modes(
    geometry: BoxCantilever,
    material: IsotropicMaterial,
    n_modes: int = 6,
    element_order: int = 2,
) -> "ModalResult":
    """Frequencies and normalised mode shapes of the box clamped on x = 0."""
    _require_int_at_least("n_modes", n_modes, 1)
    if element_order not in (1, 2):
        raise ValueError(f"element_order must be 1 or 2, got {element_order!r}")
    from skfem import MeshTet

    mesh = MeshTet.init_tensor(
        np.linspace(0.0, geometry.length_m, geometry.nodes_x),
        np.linspace(0.0, geometry.width_m, geometry.nodes_y),
        np.linspace(0.0, geometry.thickness_m, geometry.nodes_z),
    )
    return _solve_modes(mesh, material, n_modes, element_order, lambda x: np.isclose(x[0], 0.0))


def bore_clamped_modes(
    points_m: np.ndarray,
    tetrahedra: np.ndarray,
    bore_radius_m: float,
    material: IsotropicMaterial,
    n_modes: int = 6,
    element_order: int = 2,
) -> "ModalResult":
    """Modes of a tetrahedral part whose bore surface (r <= bore_radius_m about z) is fully clamped.

    Assumptions (ADR-0003): rigid bore, i.e. every displacement DOF at radius
    <= bore_radius_m * (1 + 1e-6) from the z axis is fixed. A real shaft fit is
    not rigid, so frequencies are an upper bound with respect to the support.
    The geometry is straight-sided (linear) even with P2 fields, so curved faces
    are faceted at the mesh size.
    """
    p = np.asarray(points_m, dtype=float)
    t = np.asarray(tetrahedra)
    if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] < 4 or not np.isfinite(p).all():
        raise ValueError(f"points_m must be a finite (n_points >= 4, 3) array, got shape {p.shape}")
    if (
        t.ndim != 2
        or t.shape[1] != 4
        or t.shape[0] < 1
        or not np.issubdtype(t.dtype, np.integer)
        or t.min() < 0
        or t.max() >= p.shape[0]
    ):
        raise ValueError("tetrahedra must be an (n_cells, 4) integer array of valid indices into points_m")
    _require_positive_finite("bore_radius_m", bore_radius_m)
    _require_int_at_least("n_modes", n_modes, 1)
    if element_order not in (1, 2):
        raise ValueError(f"element_order must be 1 or 2, got {element_order!r}")
    limit_m = bore_radius_m * (1.0 + _BORE_RELATIVE_TOLERANCE)
    if not (np.hypot(p[:, 0], p[:, 1]) <= limit_m).any():
        raise ValueError(f"no mesh nodes on the bore (radius <= {bore_radius_m!r} m from the z axis)")
    from skfem import MeshTet

    mesh = MeshTet(np.ascontiguousarray(p.T), np.ascontiguousarray(t.T.astype(np.int64)))
    return _solve_modes(mesh, material, n_modes, element_order, lambda x: np.hypot(x[0], x[1]) <= limit_m)


@dataclass(frozen=True)
class ModalResult:
    """Undamped modes on a linear tetrahedral mesh.

    frequencies_hz: (n_modes,) ascending.
    points_m: (n_points, 3) mesh vertices; tetrahedra: (n_cells, 4) indices.
    mode_shapes: (n_modes, n_points, 3) vertex displacements, dimensionless. Each mode is
    scaled so that the largest vertex displacement magnitude is 1 and the largest-magnitude
    component is positive: the physical amplitude of a free vibration mode is arbitrary.
    """

    frequencies_hz: np.ndarray
    points_m: np.ndarray
    tetrahedra: np.ndarray
    mode_shapes: np.ndarray


def _normalise_shape(shape: np.ndarray) -> np.ndarray:
    peak = np.linalg.norm(shape, axis=1).max()
    if not np.isfinite(peak) or peak <= 0:
        raise RuntimeError("mode shape is zero or non-finite")
    shape = shape / peak
    flat = shape.ravel()
    return shape if flat[np.argmax(np.abs(flat))] > 0 else -shape


def _solve_modes(mesh, material: IsotropicMaterial, n_modes: int, element_order: int, clamped_where) -> ModalResult:
    from scipy.sparse.linalg import eigsh
    from skfem import Basis, BilinearForm, ElementTetP1, ElementTetP2, ElementVector, asm, condense
    from skfem.helpers import dot
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    @BilinearForm
    def unit_vector_mass(u, v, _):
        return dot(u, v)

    scalar = ElementTetP2() if element_order == 2 else ElementTetP1()
    basis = Basis(mesh, ElementVector(scalar))
    lam_pa, mu_pa = lame_parameters(material.youngs_modulus_pa, material.poisson_ratio)
    stiffness = asm(linear_elasticity(lam_pa, mu_pa), basis)
    mass = asm(unit_vector_mass, basis) * material.density_kg_m3
    clamped = basis.get_dofs(clamped_where).all()
    k_free, m_free, _, free = condense(stiffness, mass, D=clamped)
    if n_modes >= k_free.shape[0]:
        raise ValueError(f"n_modes={n_modes} must be smaller than the free DOF count {k_free.shape[0]}")

    # ARPACK otherwise starts from a random vector: fix it so results are bitwise reproducible.
    start = np.random.default_rng(_ARPACK_SEED).standard_normal(k_free.shape[0])
    eigenvalues, vectors = eigsh(k_free, k=n_modes, M=m_free, sigma=0.0, which="LM", v0=start)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    if not np.isfinite(eigenvalues).all() or eigenvalues.min() <= 0:
        raise RuntimeError(f"non-physical eigenvalues for a clamped structure: {eigenvalues!r}")
    shapes = np.empty((n_modes, mesh.p.shape[1], 3))
    full = np.zeros(stiffness.shape[0])
    for i, column in enumerate(order):
        full[:] = 0.0
        full[free] = vectors[:, column]
        shapes[i] = _normalise_shape(full[basis.nodal_dofs].T)  # (3, n_vertices) -> (n_vertices, 3)
    return ModalResult(
        frequencies_hz=np.sqrt(eigenvalues) / (2.0 * math.pi),
        points_m=np.ascontiguousarray(mesh.p.T),
        tetrahedra=np.ascontiguousarray(mesh.t.T),
        mode_shapes=shapes,
    )
