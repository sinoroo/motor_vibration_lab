"""Domain module: rolling-element bearing kinematics and deterministic signal analysis.

Units: SI internally (m, s, Hz); shaft speed is given in rpm at the public boundary.
Truth label: every waveform produced by :func:`synth` is *synthetic*. It is a
qualitative illustration of impulsive bearing faults, not measured motor data.

Bearing defect frequencies use the standard rigid-body kinematic relations
(no slip), e.g. Randall & Antoni, "Rolling element bearing diagnostics - A
tutorial", MSSP 25 (2011) 485-520, Eq. (1)-(4).
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from numbers import Real
from typing import Dict, Tuple, Union

import numpy as np
from scipy.signal import hilbert, windows

from .provenance import Provenance, TruthLabel

SYNTHETIC_SIGNAL = Provenance(
    TruthLabel.SYNTHETIC,
    "synthetic waveform: 1X sine + damped impulses at BPFO/BPFI + Gaussian noise",
    "합성 신호: 1X 정현파 + BPFO/BPFI 감쇠 충격 + 가우시안 잡음",
)

DEFAULT_SEED = 42
DEFAULT_SAMPLE_RATE_HZ = 12000
DEFAULT_DURATION_S = 4


# --- validation helpers -----------------------------------------------------
def _is_real(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _require_positive_finite(name: str, value: object) -> None:
    if not (_is_real(value) and math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")


def _require_rpm(rpm: object, *, allow_zero: bool) -> None:
    ok = _is_real(rpm) and math.isfinite(rpm) and (rpm >= 0 if allow_zero else rpm > 0)
    if not ok:
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"rpm must be {bound} and finite, got {rpm!r}")


# --- input models -----------------------------------------------------------
@dataclass(frozen=True)
class BearingGeometry:
    """Rolling-element bearing geometry. Defaults: SKF 6205-2RS (CWRU drive end)."""

    ball_count: int = 9
    ball_diameter_m: float = 0.00794
    pitch_diameter_m: float = 0.03904
    contact_angle_deg: float = 0.0

    def __post_init__(self) -> None:
        n = self.ball_count
        if not (isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n >= 1):
            raise ValueError(f"ball_count must be an integer >= 1, got {n!r}")
        _require_positive_finite("ball_diameter_m", self.ball_diameter_m)
        _require_positive_finite("pitch_diameter_m", self.pitch_diameter_m)
        if self.ball_diameter_m >= self.pitch_diameter_m:
            raise ValueError(
                "ball_diameter_m must be smaller than pitch_diameter_m "
                f"(got {self.ball_diameter_m!r} >= {self.pitch_diameter_m!r})"
            )
        a = self.contact_angle_deg
        if not (_is_real(a) and math.isfinite(a) and 0 <= a < 90):
            raise ValueError(f"contact_angle_deg must be in [0, 90), got {a!r}")


@dataclass(frozen=True)
class SamplingSpec:
    sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ
    duration_s: float = DEFAULT_DURATION_S

    def __post_init__(self) -> None:
        _require_positive_finite("sample_rate_hz", self.sample_rate_hz)
        _require_positive_finite("duration_s", self.duration_s)
        if self.n_samples < 2:
            raise ValueError(
                "sampling must yield at least 2 samples "
                f"(sample_rate_hz * duration_s = {self.sample_rate_hz * self.duration_s!r})"
            )

    @property
    def n_samples(self) -> int:
        return int(self.sample_rate_hz * self.duration_s)


class FaultLocation(enum.Enum):
    NONE = "none"
    OUTER_RACE = "outer_race"
    INNER_RACE = "inner_race"


_FAULT_LABELS_KO = {"정상": FaultLocation.NONE, "외륜": FaultLocation.OUTER_RACE, "내륜": FaultLocation.INNER_RACE}
_FAULT_FREQUENCY_KEY = {FaultLocation.OUTER_RACE: "BPFO", FaultLocation.INNER_RACE: "BPFI"}


def parse_fault(fault: Union[FaultLocation, str]) -> FaultLocation:
    """Accept a :class:`FaultLocation`, its value (e.g. ``'outer_race'``) or a Korean GUI label."""
    if isinstance(fault, FaultLocation):
        return fault
    if isinstance(fault, str):
        if fault in _FAULT_LABELS_KO:
            return _FAULT_LABELS_KO[fault]
        try:
            return FaultLocation(fault)
        except ValueError:
            pass
    allowed = sorted(_FAULT_LABELS_KO) + [f.value for f in FaultLocation]
    raise ValueError(f"unknown fault label {fault!r}; expected one of {allowed}")


# --- kinematics -------------------------------------------------------------
def bearing_freq(
    rpm: float,
    n: int | None = None,
    d: float | None = None,
    D: float | None = None,
    angle: float | None = None,
    *,
    geometry: BearingGeometry | None = None,
) -> Dict[str, float]:
    """Shaft (1X) and bearing defect frequencies [Hz] for shaft speed ``rpm``.

    ``n, d, D, angle`` are legacy positional aliases for ``BearingGeometry``
    (ball count, ball diameter [m], pitch diameter [m], contact angle [deg]).
    """
    legacy = {k: v for k, v in dict(ball_count=n, ball_diameter_m=d, pitch_diameter_m=D, contact_angle_deg=angle).items() if v is not None}
    if geometry is not None and legacy:
        raise ValueError("pass either geometry or legacy n/d/D/angle arguments, not both")
    g = geometry if geometry is not None else BearingGeometry(**legacy)
    _require_rpm(rpm, allow_zero=True)

    n, d, D = g.ball_count, g.ball_diameter_m, g.pitch_diameter_m
    f = rpm / 60
    q = d / D * np.cos(np.deg2rad(g.contact_angle_deg))
    return {
        "1X": f,
        "FTF": 0.5 * f * (1 - q),
        "BPFO": n / 2 * f * (1 - q),
        "BPFI": n / 2 * f * (1 + q),
        "BSF": D / (2 * d) * f * (1 - q * q),
    }


# --- synthesis --------------------------------------------------------------
def synth(
    rpm: float,
    fault: Union[FaultLocation, str],
    fs: float = DEFAULT_SAMPLE_RATE_HZ,
    dur: float = DEFAULT_DURATION_S,
    *,
    seed: int = DEFAULT_SEED,
    geometry: BearingGeometry | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """SYNTHETIC vibration: 1X sine + damped 3 kHz impulse train at BPFO/BPFI + Gaussian noise.

    ``fs`` is the sample rate [Hz], ``dur`` the duration [s]. Returns ``(t_s, x, frequencies_hz)``
    with ``t_s`` and ``x`` of shape ``(int(fs*dur),)``. Amplitudes are dimensionless.
    """
    location = parse_fault(fault)
    spec = SamplingSpec(sample_rate_hz=fs, duration_s=dur)
    _require_rpm(rpm, allow_zero=False)

    ff = bearing_freq(rpm, geometry=geometry)
    t = np.arange(spec.n_samples) / fs
    x = 0.25 * np.sin(2 * np.pi * ff["1X"] * t)
    key = _FAULT_FREQUENCY_KEY.get(location)
    if key:
        imp = np.zeros(len(t))
        ids = (np.arange(0, dur, 1 / ff[key]) * fs).astype(int)
        imp[ids[ids < len(t)]] = 0.7
        q = np.arange(int(0.015 * fs)) / fs
        x += np.convolve(imp, np.exp(-2 * np.pi * 900 * q) * np.sin(2 * np.pi * 3000 * q), "full")[: len(t)]
    x += 0.08 * np.random.default_rng(seed).standard_normal(len(t))
    return t, x, ff


# --- analysis ---------------------------------------------------------------
def _require_signal(name: str, x: object) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size < 2:
        raise ValueError(f"{name} must contain at least 2 samples, got {arr.size}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite; first non-finite at index {int(np.argmin(np.isfinite(arr)))}")
    return arr


def envelope_spectrum(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Hann-windowed single-sided amplitude spectrum of the Hilbert envelope.

    Returns ``(frequency_hz, amplitude)``, both shape ``(len(x)//2 + 1,)``.
    """
    _require_positive_finite("sample_rate_hz", fs)
    x = _require_signal("x", x)
    y = np.abs(hilbert(x))
    y -= y.mean()
    win = windows.hann(len(y))
    return np.fft.rfftfreq(len(y), 1 / fs), 2 * np.abs(np.fft.rfft(y * win)) / win.sum()


def amplitude_spectrum(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Periodic-Hann single-sided amplitude spectrum of ``x``.

    Scaling: a bin-centred sinusoid of amplitude A reads A; the DC bin reads the mean
    (DC and, for even length, Nyquist are not doubled). Amplitude is in the units of ``x``.
    Returns ``(frequency_hz, amplitude)``, both shape ``(len(x)//2 + 1,)``.
    """
    _require_positive_finite("sample_rate_hz", fs)
    x = _require_signal("x", x)
    win = windows.hann(len(x), sym=False)
    amp = 2 * np.abs(np.fft.rfft(x * win)) / win.sum()
    amp[0] /= 2
    if len(x) % 2 == 0:
        amp[-1] /= 2
    return np.fft.rfftfreq(len(x), 1 / fs), amp


def validate_timestamps_s(t_s: object) -> np.ndarray:
    """Return ``t_s`` as a float array after checking it is 1-D, finite and strictly increasing."""
    t = _require_signal("timestamps", t_s)
    bad = np.flatnonzero(np.diff(t) <= 0)
    if bad.size:
        i = int(bad[0]) + 1
        raise ValueError(
            f"timestamps must be strictly increasing; violation at index {i} "
            f"(t[{i - 1}]={t[i - 1]!r}, t[{i}]={t[i]!r})"
        )
    return t
