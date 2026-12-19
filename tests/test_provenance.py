"""Truth-label contract (docs/specification.md): Synthetic / Computed / Measured never cross implicitly."""
import pytest

from motor_vibration_lab.provenance import Provenance, TruthLabel


def test_banner_names_the_label_in_both_languages():
    p = Provenance(TruthLabel.SYNTHETIC, "toy model", "장난감 모델")
    assert p.banner(korean=True).startswith("SYNTHETIC")
    assert "실측 아님" in p.banner(korean=True)
    en = p.banner(korean=False)
    assert en.startswith("SYNTHETIC") and "not measured" in en and en.isascii()


def test_english_description_must_be_ascii_for_vtk_overlays():
    with pytest.raises(ValueError, match="description_en must be ASCII"):
        Provenance(TruthLabel.COMPUTED, "계산", "계산")


@pytest.mark.parametrize("field", ["description_en", "description_ko"])
def test_descriptions_are_required(field):
    kwargs = dict(label=TruthLabel.COMPUTED, description_en="x", description_ko="x")
    kwargs[field] = "  "
    with pytest.raises(ValueError, match=field):
        Provenance(**kwargs)


def test_label_must_be_a_truth_label():
    with pytest.raises(TypeError, match="TruthLabel"):
        Provenance("SYNTHETIC", "x", "x")


def test_measured_requires_source_metadata():
    with pytest.raises(ValueError, match="source"):
        Provenance(TruthLabel.MEASURED, "sensor", "센서")
    p = Provenance(TruthLabel.MEASURED, "sensor", "센서", source="user file: run1.csv")
    assert "run1.csv" in p.banner(korean=False)


def test_only_measured_data_may_carry_a_source():
    with pytest.raises(ValueError, match="source"):
        Provenance(TruthLabel.SYNTHETIC, "x", "x", source="run1.csv")


def test_producers_declare_expected_labels_and_none_claims_measured():
    from motor_vibration_lab.adapters.gmsh_adapter import MESH_PROVENANCE
    from motor_vibration_lab.adapters.skfem_adapter import MODAL_PROVENANCE
    from motor_vibration_lab.core import SYNTHETIC_SIGNAL
    from motor_vibration_lab.ross_numeric import CAMPBELL_PROVENANCE

    assert SYNTHETIC_SIGNAL.label is TruthLabel.SYNTHETIC
    for p in (CAMPBELL_PROVENANCE, MESH_PROVENANCE, MODAL_PROVENANCE):
        assert p.label is TruthLabel.COMPUTED
        # Computed outputs come from proxy inputs; that limitation must stay visible.
        assert "proxy" in p.description_en and "가상" in p.description_ko
    assert "not validated CAD" in MESH_PROVENANCE.description_en
