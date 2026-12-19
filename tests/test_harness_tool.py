"""Regression tests for the evaluator harness itself (it must not crash or leave stale verdicts)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[1] / "tools" / "harness.py"


@pytest.fixture
def harness():
    spec = importlib.util.spec_from_file_location("harness_under_test", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # safe: work only happens in main()
    return module


def test_child_output_is_decoded_as_utf8_independent_of_console_code_page(harness):
    """Regression: Korean UTF-8 in pytest warnings raised UnicodeDecodeError under cp949."""
    code = "import sys; sys.stdout.buffer.write('\\uc9c4\\ub3d9 \\u2713'.encode('utf-8'))"
    rc, out = harness.run_captured([sys.executable, "-c", code])
    assert rc == 0 and "진동 ✓" in out


@pytest.mark.parametrize(
    "source, expected",
    [
        ("import plotly.io as pio\n", "imports ['plotly']"),
        ("from plotly import io\n", "imports ['plotly']"),
        ("import importlib\nimportlib.import_module('matplotlib.pyplot')\n", "imports ['matplotlib']"),
        ("__import__('PySide6')\n", "imports ['PySide6']"),
        ("result.plot_campbell()\n", "rendering call .plot_campbell()"),
        ("fig.show()\n", "rendering call .show()"),
        ("rotor.plot_rotor()\n", "rendering call .plot_rotor()"),
    ],
)
def test_boundary_flags_banned_imports_and_rendering_calls(harness, tmp_path, source, expected):
    """Regression: exact-name matching let plot_campbell() and Plotly imports through."""
    (tmp_path / "mod.py").write_text(source, encoding="utf-8")
    violations = harness.boundary_violations(tmp_path, ["mod.py"])
    assert any(expected in v for v in violations), violations


def test_boundary_allows_relative_imports_and_non_rendering_calls(harness, tmp_path):
    (tmp_path / "mod.py").write_text("from .core import synth\nrotor.run_campbell(w)\nx.shape\n", encoding="utf-8")
    assert harness.boundary_violations(tmp_path, ["mod.py"]) == []


def test_compat_shim_may_import_plotly_but_not_gui(harness, tmp_path, monkeypatch):
    (tmp_path / "shim.py").write_text("import plotly.io\nimport matplotlib\n", encoding="utf-8")
    monkeypatch.setattr(harness, "COMPAT_MODULES", frozenset({"shim.py"}))
    assert harness.boundary_violations(tmp_path, ["shim.py"]) == ["shim.py:2: imports ['matplotlib']"]


def test_every_non_gui_module_is_scanned_and_clean(harness):
    modules = harness.numeric_modules()
    for expected in ("core.py", "ross_numeric.py", "ross_compat.py", "adapters/gmsh_adapter.py", "adapters/skfem_adapter.py"):
        assert f"src/motor_vibration_lab/{expected}" in modules
    assert not any(m.endswith("gui.py") for m in modules)
    assert harness.boundary_violations() == []


def test_crashed_run_leaves_no_stale_report(harness, tmp_path, monkeypatch):
    """Regression: a crash left yesterday's PASS report in place."""
    stale = tmp_path / "harness-report.json"
    stale.write_text('{"recommendation": "PASS"}', encoding="utf-8")
    monkeypatch.setattr(harness, "REPORT", stale)

    def crash(*_a, **_k):
        raise RuntimeError("injected harness failure")

    monkeypatch.setattr(harness, "run_captured", crash)
    with pytest.raises(RuntimeError, match="injected"):
        harness.main()
    assert not stale.exists()


@pytest.mark.parametrize("require, expected_rc", [("1", 1), ("0", 0)])
def test_skipped_tests_fail_the_gate_only_when_full_coverage_is_required(harness, tmp_path, monkeypatch, require, expected_rc):
    """CI must not report PASS while gmsh/scikit-fem/ROSS/Qt tests were silently skipped."""
    report_path = tmp_path / "r.json"
    monkeypatch.setattr(harness, "REPORT", report_path)
    out = "1 passed, 1 skipped\nSKIPPED [1] tests/test_gmsh_adapter.py:6: could not import 'gmsh'\n"
    monkeypatch.setattr(harness, "run_captured", lambda *_a, **_k: (0, out))
    monkeypatch.setenv("HARNESS_REQUIRE_NO_SKIPS", require)
    assert harness.main() == expected_rc
    report = json.loads(report_path.read_text(encoding="utf-8"))
    skip = next(c for c in report["checks"] if c["name"] == "skipped-tests")
    assert "could not import 'gmsh'" in skip["detail"]
