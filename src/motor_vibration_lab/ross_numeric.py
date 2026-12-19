"""ROSS adapter: numerical arrays only (ADR-0001).

No ROSS ``plot*``/``show*`` call and no Plotly import here; ROSS is obtained via
:mod:`motor_vibration_lab.ross_compat`, which restores Plotly global state.

Truth label: results are *computed* for a proxy rotor (4 steel shaft elements,
one disk, two isotropic bearings) - not a validated motor model.

ROSS 2.3.0 contract (verified in ``Rotor.run_campbell``):
``speed_range`` is in rad/s; ``CampbellResults.wd`` is (n_speeds, frequencies) in rad/s.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from .provenance import Provenance, TruthLabel
from .ross_compat import import_ross

CAMPBELL_PROVENANCE = Provenance(
    TruthLabel.COMPUTED,
    "ROSS Campbell of a proxy rotor (4 steel shaft elements, 1 disk, 2 isotropic bearings)",
    "가상 로터의 ROSS Campbell 계산 (강철 축 4요소, 디스크 1, 등방 베어링 2)",
)

RAD_S_PER_RPM = 2.0 * math.pi / 60.0


class RossError(RuntimeError):
    """ROSS is unavailable or returned results that violate the adapter contract."""


def campbell_numeric(rpm_max: float = 12000, points: int = 121, frequencies: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Damped whirl frequencies of the proxy rotor over ``[0, rpm_max]``.

    Returns ``(speed_rpm, whirl_rpm)`` with shapes ``(points,)`` and ``(points, frequencies)``.
    """
    if not (isinstance(rpm_max, (int, float)) and not isinstance(rpm_max, bool) and math.isfinite(rpm_max) and rpm_max > 0):
        raise ValueError(f"rpm_max must be a finite number > 0, got {rpm_max!r}")
    for name, value in (("points", points), ("frequencies", frequencies)):
        if not (isinstance(value, int) and not isinstance(value, bool) and value >= (2 if name == "points" else 1)):
            raise ValueError(f"{name} must be an integer >= {2 if name == 'points' else 1}, got {value!r}")

    try:
        rs = import_ross()
    except ImportError as exc:
        raise RossError(f"ROSS (ross-rotordynamics) is not importable: {exc}") from exc

    steel = rs.Material(name="SteelLab", rho=7810, E=211e9, Poisson=0.3)
    shafts = [rs.ShaftElement(L=0.12, idl=0, odl=0.025, material=steel) for _ in range(4)]
    disk = rs.DiskElement.from_geometry(n=2, material=steel, width=0.045, i_d=0.025, o_d=0.12)
    bearings = [rs.BearingElement(n=n, kxx=1e7, kyy=1e7, cxx=1200, cyy=1200) for n in (0, 4)]
    rotor = rs.Rotor(shafts, [disk], bearings)

    speed_rpm = np.linspace(0.0, float(rpm_max), points)
    result = rotor.run_campbell(speed_rpm * RAD_S_PER_RPM, frequencies=frequencies)
    whirl_rpm = np.asarray(result.wd, dtype=float) / RAD_S_PER_RPM

    if whirl_rpm.shape != (points, frequencies) or not np.isfinite(whirl_rpm).all():
        raise RossError(
            f"unexpected Campbell result: shape {whirl_rpm.shape} (expected {(points, frequencies)}), "
            f"finite={bool(np.isfinite(whirl_rpm).all())}"
        )
    return speed_rpm, whirl_rpm
