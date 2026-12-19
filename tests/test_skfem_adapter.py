import numpy as np
import pytest

pytest.importorskip("skfem")

from motor_vibration_lab.adapters.skfem_adapter import (  # noqa: E402
    BoxCantilever,
    IsotropicMaterial,
    cantilever_modes_hz,
)

ALUMINIUM = IsotropicMaterial(youngs_modulus_pa=69e9, poisson_ratio=0.33, density_kg_m3=2700.0)


def test_modes_are_finite_positive_ascending_and_shaped():
    hz = cantilever_modes_hz(BoxCantilever(), ALUMINIUM, n_modes=6)
    assert hz.shape == (6,)
    assert np.isfinite(hz).all() and np.all(hz > 0)
    assert np.all(np.diff(hz) >= 0)


@pytest.mark.parametrize(
    "factory, message",
    [
        (lambda: IsotropicMaterial(0.0, 0.3, 2700.0), "youngs_modulus_pa"),
        (lambda: IsotropicMaterial(69e9, 0.5, 2700.0), "poisson_ratio"),
        (lambda: IsotropicMaterial(69e9, 0.3, -1.0), "density_kg_m3"),
        (lambda: BoxCantilever(length_m=0.0), "length_m"),
        (lambda: BoxCantilever(nodes_z=1), "nodes_z"),
    ],
)
def test_invalid_inputs_fail_with_specific_message(factory, message):
    with pytest.raises(ValueError, match=message):
        factory()


def test_invalid_solver_arguments_fail():
    with pytest.raises(ValueError, match="n_modes"):
        cantilever_modes_hz(BoxCantilever(), ALUMINIUM, n_modes=0)
    with pytest.raises(ValueError, match="element_order"):
        cantilever_modes_hz(BoxCantilever(), ALUMINIUM, element_order=3)
