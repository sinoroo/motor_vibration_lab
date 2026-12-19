"""Campbell adapter contract: orientation, units, finiteness (spec acceptance criterion 4)."""
import numpy as np
import pytest

from motor_vibration_lab.ross_numeric import campbell_numeric


@pytest.fixture(scope="module")
def campbell():
    pytest.importorskip("ross")
    return campbell_numeric(rpm_max=12000, points=3)


def test_campbell_orientation_rows_are_speeds(campbell):
    speed_rpm, whirl_rpm = campbell
    assert speed_rpm.shape == (3,) and np.allclose(speed_rpm, [0.0, 6000.0, 12000.0])
    assert whirl_rpm.ndim == 2 and whirl_rpm.shape == (3, 6)
    assert np.isfinite(whirl_rpm).all() and np.all(whirl_rpm > 0)


def test_campbell_units_are_rpm_and_split_from_standstill_pairs(campbell):
    _, whirl_rpm = campbell
    # Isotropic bearings: forward/backward whirl pairs coincide at standstill.
    assert whirl_rpm[0, 0] == pytest.approx(whirl_rpm[0, 1], rel=1e-6)
    # Regression baseline (ROSS 2.3.0, this proxy rotor): ~5557 rpm = ~92.6 Hz = ~582 rad/s.
    # Returning Hz or rad/s instead of rpm would miss this by a factor of 60 or ~9.5.
    assert whirl_rpm[0, 0] == pytest.approx(5556.7, rel=0.01)
    # Gyroscopic splitting: the pair separates once the rotor spins.
    assert abs(whirl_rpm[2, 1] - whirl_rpm[2, 0]) > abs(whirl_rpm[0, 1] - whirl_rpm[0, 0])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(rpm_max=0), "rpm_max"),
        (dict(rpm_max=float("nan")), "rpm_max"),
        (dict(points=1), "points"),
        (dict(frequencies=0), "frequencies"),
    ],
)
def test_invalid_arguments_fail_before_importing_ross(kwargs, message):
    with pytest.raises(ValueError, match=message):
        campbell_numeric(**kwargs)
