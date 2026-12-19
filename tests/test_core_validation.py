"""Input-validation contract for the domain module (specification: invalid inputs fail specifically)."""
import math

import numpy as np
import pytest

from motor_vibration_lab.core import (
    BearingGeometry,
    FaultLocation,
    SamplingSpec,
    bearing_freq,
    envelope_spectrum,
    parse_fault,
    synth,
    validate_timestamps_s,
)


# --- bearing geometry -------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(ball_count=0), "ball_count"),
        (dict(ball_count=9.5), "ball_count"),
        (dict(ball_diameter_m=0.0), "ball_diameter_m"),
        (dict(pitch_diameter_m=math.nan), "pitch_diameter_m"),
        (dict(ball_diameter_m=0.05, pitch_diameter_m=0.03), "ball_diameter_m must be smaller"),
        (dict(contact_angle_deg=90.0), "contact_angle_deg"),
        (dict(contact_angle_deg=-1.0), "contact_angle_deg"),
    ],
)
def test_invalid_bearing_geometry_fails_with_specific_message(kwargs, message):
    with pytest.raises(ValueError, match=message):
        BearingGeometry(**kwargs)


def test_bearing_freq_legacy_arguments_are_validated():
    with pytest.raises(ValueError, match="ball_diameter_m must be smaller"):
        bearing_freq(1000, d=0.05, D=0.03)
    with pytest.raises(ValueError, match="ball_count"):
        bearing_freq(1000, n=0)


@pytest.mark.parametrize("rpm", [-1.0, math.nan, math.inf])
def test_bearing_freq_rejects_invalid_speed(rpm):
    with pytest.raises(ValueError, match="rpm"):
        bearing_freq(rpm)


def test_bearing_freq_geometry_object_matches_legacy_arguments():
    geom = BearingGeometry(ball_count=9, ball_diameter_m=0.00794, pitch_diameter_m=0.03904)
    assert bearing_freq(1772, geometry=geom) == bearing_freq(1772)


def test_bearing_freq_rejects_mixed_geometry_specifications():
    with pytest.raises(ValueError, match="either geometry or"):
        bearing_freq(1772, n=8, geometry=BearingGeometry())


def test_bearing_multiples_match_published_cwru_6205_drive_end_values():
    # SKF 6205-2RS JEM geometry; multiples of shaft speed from the CWRU Bearing Data Center.
    f = bearing_freq(60.0)
    assert f["FTF"] == pytest.approx(0.3983, abs=1e-4)
    assert f["BPFO"] == pytest.approx(3.5848, abs=1e-4)
    assert f["BPFI"] == pytest.approx(5.4152, abs=1e-4)


# --- sampling / synthesis ---------------------------------------------------
@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(sample_rate_hz=0.0), "sample_rate_hz"),
        (dict(sample_rate_hz=-1.0), "sample_rate_hz"),
        (dict(duration_s=0.0), "duration_s"),
        (dict(duration_s=math.nan), "duration_s"),
        (dict(sample_rate_hz=10.0, duration_s=0.1), "at least 2 samples"),
    ],
)
def test_invalid_sampling_fails_with_specific_message(kwargs, message):
    with pytest.raises(ValueError, match=message):
        SamplingSpec(**kwargs)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(fs=0), "sample_rate_hz"),
        (dict(fs=-1), "sample_rate_hz"),
        (dict(dur=0), "duration_s"),
    ],
)
def test_synth_rejects_nonpositive_sampling(kwargs, message):
    with pytest.raises(ValueError, match=message):
        synth(1772, "정상", **kwargs)


def test_synth_requires_positive_speed():
    with pytest.raises(ValueError, match="rpm must be > 0"):
        synth(0, "외륜")


def test_unknown_fault_label_fails_instead_of_silently_returning_healthy_signal():
    with pytest.raises(ValueError, match="unknown fault"):
        synth(1772, "outer")


def test_fault_labels_and_enum_are_equivalent():
    assert parse_fault("외륜") is FaultLocation.OUTER_RACE
    assert parse_fault("inner_race") is FaultLocation.INNER_RACE
    for label, enum in (("정상", FaultLocation.NONE), ("외륜", FaultLocation.OUTER_RACE), ("내륜", FaultLocation.INNER_RACE)):
        assert np.array_equal(synth(1772, label)[1], synth(1772, enum)[1])


def test_seed_is_explicit_and_controls_noise():
    a = synth(1772, FaultLocation.NONE, seed=1)[1]
    assert np.array_equal(a, synth(1772, FaultLocation.NONE, seed=1)[1])
    assert not np.array_equal(a, synth(1772, FaultLocation.NONE, seed=2)[1])


# --- spectrum ---------------------------------------------------------------
@pytest.mark.parametrize(
    "x, fs, message",
    [
        (np.ones(16), 0.0, "sample_rate_hz"),
        (np.ones(16), math.nan, "sample_rate_hz"),
        (np.ones(1), 100.0, "at least 2 samples"),
        (np.ones((4, 4)), 100.0, "1-D"),
        (np.array([0.0, math.nan, 1.0]), 100.0, "finite"),
    ],
)
def test_envelope_spectrum_rejects_invalid_input(x, fs, message):
    with pytest.raises(ValueError, match=message):
        envelope_spectrum(x, fs)


# --- timestamps -------------------------------------------------------------
@pytest.mark.parametrize(
    "t_s, message",
    [
        ([0.0, 0.1, 0.1, 0.3], r"strictly increasing.*index 2"),
        ([0.0, 0.2, 0.1], r"strictly increasing.*index 2"),
        ([0.0, math.nan, 0.2], "finite"),
        ([0.0], "at least 2 samples"),
        ([[0.0, 1.0]], "1-D"),
    ],
)
def test_invalid_timestamps_fail_with_specific_message(t_s, message):
    with pytest.raises(ValueError, match=message):
        validate_timestamps_s(t_s)


def test_valid_timestamps_are_returned_as_float_array():
    t = validate_timestamps_s([0, 1, 2])
    assert t.dtype == float and t.shape == (3,)
