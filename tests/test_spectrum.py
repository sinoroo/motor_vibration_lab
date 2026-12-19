"""Spectrum contract (specification: finite bins/amplitudes; dominant 1X within one FFT bin)."""
import math

import numpy as np
import pytest

from motor_vibration_lab.core import amplitude_spectrum, synth


def test_bin_centred_sine_reads_its_amplitude_and_frequency():
    fs_hz, n = 1000.0, 1000
    t_s = np.arange(n) / fs_hz
    f_hz, amp = amplitude_spectrum(0.3 * np.sin(2 * np.pi * 50.0 * t_s), fs_hz)
    k = int(np.argmax(amp))
    assert f_hz[k] == pytest.approx(50.0)
    assert amp[k] == pytest.approx(0.3, rel=1e-9)


def test_dc_is_not_doubled():
    _, amp = amplitude_spectrum(np.full(64, 2.5), 100.0)
    assert amp[0] == pytest.approx(2.5, rel=1e-12)


@pytest.mark.parametrize("n", [64, 65])
def test_shapes_bins_and_finiteness(n):
    f_hz, amp = amplitude_spectrum(np.random.default_rng(0).standard_normal(n), 200.0)
    assert f_hz.shape == amp.shape == (n // 2 + 1,)
    assert f_hz[0] == 0.0 and np.all(np.diff(f_hz) > 0) and f_hz[-1] <= 100.0
    assert np.isfinite(amp).all() and np.all(amp >= 0)


def test_normal_synthetic_case_dominant_peak_is_1x_within_one_bin():
    """Acceptance criterion: dominant 1X within one FFT bin in the normal synthetic case."""
    fs_hz = 12000
    t_s, x, ff = synth(1772, "정상", fs=fs_hz)
    f_hz, amp = amplitude_spectrum(x, fs_hz)
    bin_hz = fs_hz / len(x)
    k = 1 + int(np.argmax(amp[1:]))  # exclude DC
    assert abs(f_hz[k] - ff["1X"]) <= bin_hz
    # 1X is synthesised with amplitude 0.25; it sits 0.13 bin off-centre (Hann scalloping < 2 %).
    assert amp[k] == pytest.approx(0.25, rel=0.03)


@pytest.mark.parametrize(
    "x, fs, message",
    [
        (np.ones(16), 0.0, "sample_rate_hz"),
        (np.ones(16), math.inf, "sample_rate_hz"),
        (np.ones(1), 100.0, "at least 2 samples"),
        (np.ones((4, 4)), 100.0, "1-D"),
        (np.array([0.0, math.nan, 1.0]), 100.0, "finite"),
    ],
)
def test_invalid_input_fails_with_specific_message(x, fs, message):
    with pytest.raises(ValueError, match=message):
        amplitude_spectrum(x, fs)
