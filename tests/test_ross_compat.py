"""Regression tests: importing ROSS must not leak Plotly global state (AGENTS.md rule 4)."""
import subprocess
import sys

import pytest

pio = pytest.importorskip("plotly.io")

from motor_vibration_lab.ross_compat import with_plotly_template_guard  # noqa: E402


@pytest.fixture
def plotly_state():
    cls = type(pio.templates)
    before = (pio.templates.default, "__setitem__" in cls.__dict__, cls.__setitem__)
    yield before
    pio.templates.default = before[0]


def _state():
    cls = type(pio.templates)
    return pio.templates.default, "__setitem__" in cls.__dict__, cls.__setitem__


def test_guard_restores_default_template_changed_by_importer(plotly_state):
    """Regression: the old guard forced templates.default to 'none' after importing ROSS."""

    def importer_that_changes_default():
        pio.templates.default = "none"  # stands in for ROSS's `default = "ross"`
        return "imported"

    assert with_plotly_template_guard(importer_that_changes_default) == "imported"
    assert _state() == plotly_state


def test_guard_restores_state_when_import_fails(plotly_state):
    def failing_importer():
        pio.templates.default = "none"
        raise ImportError("injected import failure")

    with pytest.raises(ImportError, match="injected"):
        with_plotly_template_guard(failing_importer)
    assert _state() == plotly_state


def test_guard_does_not_swallow_unrelated_template_errors(plotly_state):
    def importer_with_bad_template():
        pio.templates["mvl_bad_template"] = 12345  # not a Template: unrelated error

    with pytest.raises((ValueError, TypeError)):
        with_plotly_template_guard(importer_with_bad_template)
    assert _state() == plotly_state


def test_campbell_numeric_does_not_leak_plotly_default_in_fresh_process():
    """Regression: campbell_numeric() left plotly.io.templates.default == 'none'."""
    pytest.importorskip("ross")
    code = (
        "import plotly.io as pio; before = pio.templates.default\n"
        "from motor_vibration_lab.ross_numeric import campbell_numeric\n"
        "campbell_numeric(rpm_max=100, points=2)\n"
        "assert pio.templates.default == before, (before, pio.templates.default)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr.decode("utf-8", errors="replace")[-2000:]


def test_real_ross_import_preserves_plotly_default_in_fresh_process():
    pytest.importorskip("ross")
    code = (
        "import plotly.io as pio; before = pio.templates.default\n"
        "from motor_vibration_lab.ross_compat import import_ross; rs = import_ross()\n"
        "assert hasattr(rs, 'Rotor')\n"
        "assert pio.templates.default == before, (before, pio.templates.default)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr.decode("utf-8", errors="replace")[-2000:]
