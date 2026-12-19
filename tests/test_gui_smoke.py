"""Headless Qt smoke tests for GUI handlers (no screenshots, no network).

Error dialogs are intercepted so that a handler failure becomes a test failure
instead of a blocking modal window.
"""
import functools
import logging
import os
import threading
import time
import warnings

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
QtCore = pytest.importorskip("PySide6.QtCore")

_AUTO = object()
JOB_KEYS = ("ross", "mesh", "fem", "disk")
ALL_OFF = [False] * len(JOB_KEYS)
ALL_ON = [True] * len(JOB_KEYS)


def wait_until(predicate, timeout_s=120.0):
    """Pump the Qt event loop until ``predicate()`` is true (queued job signals need it)."""
    app = QtWidgets.QApplication.instance()
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"condition not met within {timeout_s} s")
        app.processEvents()
        time.sleep(0.005)


def run_job(win, handler):
    handler()
    wait_until(lambda: not win.busy)


class Gate:
    """Fake compute function that blocks until released, recording the calling thread."""

    def __init__(self, result):
        self.event = threading.Event()
        self.result = result
        self.calls = 0
        self.threads = []
        self.returned = False

    def __call__(self, *_args, **_kwargs):
        self.calls += 1
        self.threads.append(threading.current_thread())
        if not self.event.wait(10):
            raise TimeoutError("test gate was never released")
        self.returned = True
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


@pytest.fixture
def make_gate():
    gates = []

    def factory(result):
        gates.append(Gate(result))
        return gates[-1]

    yield factory
    for g in gates:  # never leave a worker blocked
        g.event.set()


@pytest.fixture
def make_window(monkeypatch):
    created = []

    def factory(korean_font=_AUTO):
        errors = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "critical",
            staticmethod(lambda _parent, title, text: errors.append((title, text))),
        )
        from motor_vibration_lab import gui

        if korean_font is not _AUTO:
            monkeypatch.setattr(gui, "find_korean_font", lambda: korean_font)
        QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        win = gui.Win()
        win.errors = errors
        created.append(win)
        return win

    yield factory
    for win in created:
        wait_until(lambda: not win.busy, timeout_s=60)
        win.close()  # closeEvent waits for the worker and releases the 3D view
    app = QtWidgets.QApplication.instance()
    if app is not None:
        app.processEvents()


@pytest.fixture
def window(make_window):
    return make_window()


def _figure_banner(win):
    return win.plot.banner.get_text() if win.plot.banner is not None else ""


def _fake_campbell():
    return np.array([0.0, 1000.0]), np.full((2, 6), 5000.0)


def test_fem_handler_completes_without_error_dialog(window):
    """Regression: vector P1 basis + scalar mass form raised a broadcast error."""
    pytest.importorskip("skfem")
    window.errors.clear()
    run_job(window, window.fem)
    assert window.errors == []
    heights = [p.get_height() for p in window.plot.ax.patches]
    assert len(heights) == 6 and all(h > 0 for h in heights)


def test_mesh_handler_completes_without_error_dialog(window):
    """Regression: meshio .vtu export of gmsh 4.1 cell sets raised IndexError."""
    pytest.importorskip("gmsh")
    if window.pv is None:
        pytest.skip("PyVistaQt interactor unavailable in this environment")
    window.errors.clear()
    run_job(window, window.mesh)
    assert window.errors == []


# --- truth labels (AGENTS.md rule 1, specification "Truth labels") ----------
def test_signal_view_is_labelled_synthetic_in_panel_figure_and_log(window):
    # Win() renders the synthetic signal on start-up.
    assert "SYNTHETIC" in window.truth.text()
    assert "SYNTHETIC" in _figure_banner(window)
    assert "[SYNTHETIC]" in window.msg.toPlainText()


def test_campbell_view_is_labelled_computed(window, monkeypatch):
    from motor_vibration_lab import gui

    monkeypatch.setattr(gui, "campbell_numeric", _fake_campbell)
    run_job(window, window.ross)
    assert window.errors == []
    assert "COMPUTED" in window.truth.text() and "SYNTHETIC" not in window.truth.text()
    assert "COMPUTED" in _figure_banner(window)


def test_fem_view_is_labelled_computed(window):
    pytest.importorskip("skfem")
    run_job(window, window.fem)
    assert "COMPUTED" in window.truth.text() and "COMPUTED" in _figure_banner(window)
    assert _figure_banner(window).count("COMPUTED") == 1  # banner replaced, not stacked


def test_mesh_view_is_labelled_computed_proxy_geometry(window):
    pytest.importorskip("gmsh")
    if window.pv is None:
        pytest.skip("PyVistaQt interactor unavailable in this environment")
    run_job(window, window.mesh)
    assert "COMPUTED" in window.truth.text() and "CAD" in window.truth.text()
    # Korean or English depending on the installed font; both name CAD explicitly.
    assert window.pv_banner is not None and "COMPUTED" in window.pv_banner and "CAD" in window.pv_banner


def test_failed_job_does_not_keep_a_stale_label_claiming_new_data(window, monkeypatch):
    from motor_vibration_lab import gui

    def boom():
        raise RuntimeError("injected ROSS failure")

    monkeypatch.setattr(gui, "campbell_numeric", boom)
    run_job(window, window.ross)
    assert window.errors and "injected ROSS failure" in window.errors[0][1]
    # The figure still shows the synthetic signal, so the label must still say so.
    assert "SYNTHETIC" in window.truth.text() and "SYNTHETIC" in _figure_banner(window)


# --- fonts ------------------------------------------------------------------
def _render_everything(win, monkeypatch):
    from motor_vibration_lab import gui

    monkeypatch.setattr(gui, "campbell_numeric", _fake_campbell)
    win.signal()
    run_job(win, win.ross)
    win.plot.draw()
    win.resize(900, 600)  # redraw outside handler code paths
    win.plot.draw()


def _missing_glyph_warnings(record):
    return [str(w.message) for w in record if "missing from font" in str(w.message)]


def test_korean_font_renders_without_missing_glyph_warnings(make_window, monkeypatch):
    """Regression: Hangul titles/labels rendered as tofu with the default DejaVu Sans font."""
    from motor_vibration_lab import gui

    if gui.find_korean_font() is None:
        pytest.skip("no Korean-capable font installed")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        win = make_window()
        _render_everything(win, monkeypatch)
    assert win.plot.korean
    assert _missing_glyph_warnings(record) == []


def test_without_korean_font_plots_fall_back_to_english(make_window, monkeypatch):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        win = make_window(korean_font=None)
        _render_everything(win, monkeypatch)
    assert not win.plot.korean
    assert win.plot.ax.get_title().isascii() and _figure_banner(win).isascii()
    assert _missing_glyph_warnings(record) == []


def test_font_selection_does_not_mutate_global_matplotlib_rcparams(make_window, monkeypatch):
    import matplotlib

    before = list(matplotlib.rcParams["font.family"])
    win = make_window()
    _render_everything(win, monkeypatch)
    assert list(matplotlib.rcParams["font.family"]) == before


# --- background jobs (AGENTS.md rule 8, specification: responsive GUI, cancellation) ---
def _job_buttons_enabled(win):
    return [win.buttons[k].isEnabled() for k in JOB_KEYS]


def test_long_job_runs_off_the_ui_thread_and_ui_stays_responsive(window, make_gate, monkeypatch):
    """Regression: ROSS/FEM/Gmsh ran on the UI thread and froze the window (~14 s for Campbell)."""
    from motor_vibration_lab import gui

    gate = make_gate(_fake_campbell())
    monkeypatch.setattr(gui, "campbell_numeric", gate)
    t0 = time.perf_counter()
    window.ross()
    assert time.perf_counter() - t0 < 0.5  # handler returns immediately
    assert window.busy and not window.progress.isHidden()
    assert _job_buttons_enabled(window) == ALL_OFF and window.cancel_button.isEnabled()

    ticks = []
    timer = QtCore.QTimer()
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(5)
    wait_until(lambda: len(ticks) >= 5, timeout_s=5)  # event loop keeps running during the job
    timer.stop()
    assert "SYNTHETIC" in window.truth.text()  # nothing is labelled COMPUTED before it exists

    gate.event.set()
    wait_until(lambda: not window.busy)
    assert gate.threads and gate.threads[0] is not threading.main_thread()
    assert window.errors == [] and "COMPUTED" in window.truth.text()
    assert _job_buttons_enabled(window) == ALL_ON and not window.cancel_button.isEnabled()
    assert window.progress.isHidden()


def test_only_one_job_runs_at_a_time(window, make_gate, monkeypatch):
    from motor_vibration_lab import gui

    gate = make_gate(_fake_campbell())
    monkeypatch.setattr(gui, "campbell_numeric", gate)
    fem_calls = []
    monkeypatch.setattr(gui, "cantilever_modes", lambda *a, **k: fem_calls.append(1))
    window.ross()
    window.fem()  # handlers called directly, bypassing the disabled buttons
    window.ross()
    assert "실행 중" in window.msg.toPlainText()
    gate.event.set()
    wait_until(lambda: not window.busy)
    assert gate.calls == 1 and fem_calls == []


def test_cancel_discards_result_and_keeps_previous_view_and_label(window, make_gate, monkeypatch):
    from motor_vibration_lab import gui

    gate = make_gate(_fake_campbell())
    monkeypatch.setattr(gui, "campbell_numeric", gate)
    title_before = window.plot.ax.get_title()
    window.ross()
    window.cancel_job()
    # The library call cannot be pre-empted: the worker is still busy, so no new job may start.
    assert window.busy and _job_buttons_enabled(window) == ALL_OFF
    assert not window.cancel_button.isEnabled()
    gate.event.set()
    wait_until(lambda: not window.busy)
    assert window.errors == []
    assert window.plot.ax.get_title() == title_before
    assert "SYNTHETIC" in window.truth.text() and "SYNTHETIC" in _figure_banner(window)
    assert "취소" in window.msg.toPlainText()
    assert _job_buttons_enabled(window) == ALL_ON


def test_error_after_cancel_is_logged_not_shown_as_dialog(window, make_gate, monkeypatch):
    from motor_vibration_lab import gui

    gate = make_gate(RuntimeError("late failure"))
    monkeypatch.setattr(gui, "campbell_numeric", gate)
    window.ross()
    window.cancel_job()
    gate.event.set()
    wait_until(lambda: not window.busy)
    assert window.errors == [] and "late failure" in window.msg.toPlainText()


def test_closing_the_window_waits_for_the_running_worker(make_window, make_gate, monkeypatch):
    from motor_vibration_lab import gui

    gate = make_gate(_fake_campbell())
    monkeypatch.setattr(gui, "campbell_numeric", gate)
    win = make_window()
    win.ross()
    threading.Timer(0.2, gate.event.set).start()
    win.close()
    assert gate.returned  # no worker thread outlives the window


def test_real_campbell_job_completes_on_worker_thread(window, monkeypatch):
    pytest.importorskip("ross")
    from motor_vibration_lab import gui, ross_numeric

    monkeypatch.setattr(gui, "campbell_numeric", functools.partial(ross_numeric.campbell_numeric, rpm_max=3000, points=3))
    run_job(window, window.ross)
    assert window.errors == [] and "COMPUTED" in window.truth.text()
    assert len(window.plot.ax.get_lines()) == 6


# --- 3D view (PyVista plan: A overlay/cleanup/inputs, B mode shapes, C disk FEM) ---
def _require_3d(win):
    pytest.importorskip("gmsh")
    pytest.importorskip("skfem")
    if win.pv is None:
        pytest.skip("PyVistaQt interactor unavailable in this environment")


def _fast_disk_inputs(win):
    win.mesh_size_mm.setValue(12.0)  # ~1.6 s for the disk modal job


def test_vtk_overlay_text_removes_mathtext_triggers():
    """VTK routes strings containing '|' or '$' to MathText, which ignores font_file."""
    from motor_vibration_lab.gui import vtk_overlay_text

    assert vtk_overlay_text("COMPUTED | a $x$") == "COMPUTED - a x"


def _overlay_dark_pixels(text, font_file):
    pv = pytest.importorskip("pyvista")
    from motor_vibration_lab.gui import add_overlay_text

    plotter = pv.Plotter(off_screen=True, window_size=(900, 120))
    try:
        plotter.set_background("white")
        add_overlay_text(plotter, text, name="t", font_file=font_file, color="black", position=(0.01, 0.4), font_size=12)
        image = plotter.screenshot(return_img=True)
    finally:
        plotter.close()
    return int((image.sum(axis=2) < 300).sum())


def test_hangul_overlay_is_drawn_with_the_korean_font_file(caplog):
    """Regression: Hangul in the VTK overlay was drawn as blanks or dummy boxes."""
    from motor_vibration_lab import gui

    font = gui.find_korean_font()
    if font is None:
        pytest.skip("no Korean-capable font installed")
    text = "COMPUTED | 가상 환형 디스크 메쉬 (실측 아님)"
    with caplog.at_level(logging.WARNING):
        with_font = _overlay_dark_pixels(text, font)
        without_font = _overlay_dark_pixels(text, None)
    assert with_font > 2 * without_font
    assert [r.getMessage() for r in caplog.records if "glyph" in r.getMessage()] == []


def test_3d_tab_shows_a_guide_before_any_job(window):
    if window.pv is None:
        pytest.skip("PyVistaQt interactor unavailable in this environment")
    assert "Gmsh" in window.pv_banner
    assert window.mode_select.count() == 0 and not window.mode_select.isEnabled()


def test_mesh_rerender_does_not_accumulate_actors(window):
    _require_3d(window)
    _fast_disk_inputs(window)
    run_job(window, window.mesh)
    first = sorted(window.pv.renderer.actors)
    run_job(window, window.mesh)
    assert window.errors == []
    assert len(window.pv.renderer.actors) == len(first)


def test_mesh_info_reports_counts_and_quality(window):
    _require_3d(window)
    _fast_disk_inputs(window)
    run_job(window, window.mesh)
    text = window.mesh_info.text()
    assert "절점" in text and "사면체" in text and "품질" in text


def test_without_korean_font_3d_overlay_is_ascii(make_window):
    win = make_window(korean_font=None)
    _require_3d(win)
    assert win.pv_banner.isascii()
    _fast_disk_inputs(win)
    run_job(win, win.mesh)
    assert win.errors == [] and win.pv_banner.isascii() and "|" not in win.pv_banner


def test_geometry_inputs_are_passed_in_si_units(window, monkeypatch):
    _require_3d(window)
    from motor_vibration_lab import gui

    captured = {}

    def fake_mesh(geometry, max_element_size_m):
        captured.update(geometry=geometry, size_m=max_element_size_m)
        raise RuntimeError("stop after capture")

    monkeypatch.setattr(gui, "mesh_annular_disk", fake_mesh)
    window.outer_d_mm.setValue(100.0)
    window.inner_d_mm.setValue(20.0)
    window.thickness_mm.setValue(5.0)
    window.mesh_size_mm.setValue(8.0)
    run_job(window, window.mesh)
    g = captured["geometry"]
    assert (g.outer_radius_m, g.inner_radius_m, g.thickness_m) == pytest.approx((0.05, 0.01, 0.005))
    assert captured["size_m"] == pytest.approx(0.008)


def test_invalid_geometry_inputs_show_error_and_start_no_job(window):
    if window.pv is None:
        pytest.skip("PyVistaQt interactor unavailable in this environment")
    window.outer_d_mm.setValue(30.0)
    window.inner_d_mm.setValue(40.0)
    window.disk_modal()
    assert not window.busy
    assert window.errors and "inner_radius_m" in window.errors[0][1]


def test_fem_job_shows_mode_shape_with_arbitrary_scale_note(window):
    _require_3d(window)
    run_job(window, window.fem)
    assert window.errors == []
    assert window.mode_select.count() == 6 and window.mode_select.isEnabled()
    assert "COMPUTED" in window.pv_banner
    detail = window.pv_detail
    assert ("Mode 1" in detail or "모드 1" in detail) and ("arbitrary" in detail or "임의" in detail)
    magnitude = window.pv_mode_grid.point_data["|u|"]
    assert np.isfinite(magnitude).all() and magnitude.max() == pytest.approx(1.0)
    assert window.tabs.currentWidget() is window.pv.interactor


def test_mode_selector_switches_displayed_mode_without_recomputing(window, monkeypatch):
    _require_3d(window)
    from motor_vibration_lab import gui

    run_job(window, window.fem)
    calls = []
    monkeypatch.setattr(gui, "cantilever_modes", lambda *a, **k: calls.append(1))
    hz = window.modal_result.frequencies_hz
    window.mode_select.setCurrentIndex(2)
    assert ("Mode 3" in window.pv_detail or "모드 3" in window.pv_detail) and f"{hz[2]:.1f}" in window.pv_detail
    assert calls == [] and not window.busy


def test_disk_modal_job_labels_bore_clamped_assumption(window):
    _require_3d(window)
    _fast_disk_inputs(window)
    run_job(window, window.disk_modal)
    assert window.errors == []
    assert window.mode_select.count() == 6
    assert len(window.plot.ax.patches) == 6
    assert "COMPUTED" in window.truth.text() and "내경" in window.truth.text()
    assert "COMPUTED" in window.pv_banner and ("bore" in window.pv_banner or "내경" in window.pv_banner)


def test_mesh_job_clears_a_previous_mode_shape_view(window):
    _require_3d(window)
    _fast_disk_inputs(window)
    run_job(window, window.fem)
    run_job(window, window.mesh)
    assert window.mode_select.count() == 0 and not window.mode_select.isEnabled()
    assert window.modal_result is None and window.pv_detail == ""


def test_closing_the_window_releases_the_3d_view(make_window):
    win = make_window()
    if win.pv is None:
        pytest.skip("PyVistaQt interactor unavailable in this environment")
    win.close()
    assert win.pv_closed
    win.close()  # idempotent
