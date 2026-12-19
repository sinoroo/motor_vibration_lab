"""Composition root and presentation (no equations here).

Truth labels: every view shows its label (SYNTHETIC / COMPUTED / MEASURED) in the side
panel, the figure/3D overlay and the message log. A label is only updated after a job
succeeds, so a failed or cancelled job never leaves a label that claims new data.

Jobs: ROSS, Gmsh and scikit-fem run on a dedicated single-thread QThreadPool, one job at
a time. The worker only computes; all Qt/Matplotlib/VTK work happens on the UI thread
when the result arrives through a queued signal.
Cancellation discards the result: the running library call (ROSS, Gmsh, ARPACK) cannot
be pre-empted, so a cancelled job keeps running until that call returns, its result or
error is then discarded, and the previous view and label are kept. Job buttons stay
disabled until the worker has returned. Closing the window waits for the worker.

Fonts: Hangul is rendered with a per-artist Korean font when one is installed;
otherwise plot text falls back to English. Global Matplotlib rcParams are not changed.
The VTK overlay uses the same font file; strings containing '|' or '$' are rewritten
first, because VTK sends them to its MathText backend, which ignores ``font_file``.

3D view: Gmsh meshes and mode shapes. Mode shapes have an arbitrary amplitude; the
peak is drawn as MODE_SHAPE_DISPLAY_FRACTION of the largest part dimension and the
overlay says so.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QWidget,
)

from .adapters.gmsh_adapter import MESH_PROVENANCE, AnnularDiskGeometry, TetMesh, mesh_annular_disk, tet_radius_ratio
from .adapters.skfem_adapter import (
    BORE_MODAL_PROVENANCE,
    MODAL_PROVENANCE,
    BoxCantilever,
    IsotropicMaterial,
    ModalResult,
    bore_clamped_modes,
    cantilever_modes,
)
from .core import DEFAULT_SAMPLE_RATE_HZ, SYNTHETIC_SIGNAL, envelope_spectrum, synth
from .provenance import Provenance, TruthLabel
from .ross_numeric import CAMPBELL_PROVENANCE, campbell_numeric

# Nominal handbook aluminium (not a measured property of any specific motor part).
ALUMINIUM_NOMINAL = IsotropicMaterial(youngs_modulus_pa=69e9, poisson_ratio=0.33, density_kg_m3=2700.0)

KOREAN_FONT_FAMILIES = ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "AppleGothic")
_LABEL_COLORS = {TruthLabel.SYNTHETIC: "#b35900", TruthLabel.COMPUTED: "#1f4e99", TruthLabel.MEASURED: "#1b7a1b"}
JOB_KEYS = ("ross", "mesh", "fem", "disk")
N_MODES = 6
# Display only: peak mode-shape displacement drawn as this share of the largest part dimension.
MODE_SHAPE_DISPLAY_FRACTION = 0.08
# Element sizes below this make the disk modal job take tens of seconds or more.
SLOW_MESH_SIZE_M = 0.004


def vtk_overlay_text(text: str) -> str:
    """Rewrite characters that make VTK use MathText (which ignores ``font_file``)."""
    return text.replace("|", "-").replace("$", "")


def add_overlay_text(
    plotter,
    text: str,
    *,
    name: str,
    font_file: Optional[str] = None,
    color: str = "black",
    position: tuple = (0.01, 0.95),
    font_size: int = 9,
):
    """Viewport-anchored overlay; Hangul needs ``font_file`` (VTK's default font has none)."""
    kwargs = {"font_file": font_file} if font_file else {}
    return plotter.add_text(
        vtk_overlay_text(text), position=position, viewport=True, font_size=font_size, color=color, name=name, **kwargs
    )


def find_korean_font() -> Optional[str]:
    """Path of the first installed Hangul-capable font, or ``None``."""
    for family in KOREAN_FONT_FAMILIES:
        try:
            return font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            continue
    return None


# --- background jobs ----------------------------------------------------------
class _JobSignals(QObject):
    succeeded = Signal(int, object)
    failed = Signal(int, str)


class _JobRunnable(QRunnable):
    """Runs ``compute`` on a pool thread. ``compute`` must not touch Qt objects."""

    def __init__(self, job_id: int, compute: Callable[[], Any], signals: _JobSignals):
        super().__init__()
        self._job_id = job_id
        self._compute = compute
        self._signals = signals

    def run(self) -> None:  # pool thread
        try:
            result = self._compute()
        except BaseException as e:  # always release the UI; the error is reported there
            self._signals.failed.emit(self._job_id, f"{type(e).__name__}: {e}")
        else:
            self._signals.succeeded.emit(self._job_id, result)


@dataclass
class _ActiveJob:
    job_id: int
    title: str
    render: Callable[[Any], None]
    cancelled: bool = False


# --- presentation ---------------------------------------------------------------
class Plot(Canvas):
    def __init__(self, korean_font_path: Optional[str]):
        self.fig = Figure()
        self.ax = self.fig.add_subplot(111)
        self.korean = korean_font_path is not None
        self._font_kw = {"fontproperties": font_manager.FontProperties(fname=korean_font_path)} if self.korean else {}
        self.fig.subplots_adjust(top=0.85)
        self.banner = self.fig.text(0.01, 0.985, "", ha="left", va="top", fontsize=8, wrap=True, **self._font_kw)
        super().__init__(self.fig)

    def tr(self, ko: str, en: str) -> str:
        return ko if self.korean else en

    def finish(self, provenance: Provenance, title: tuple, xlabel: tuple, ylabel: tuple) -> None:
        """Apply (ko, en) texts and the truth banner, then redraw."""
        self.ax.set_title(self.tr(*title), **self._font_kw)
        self.ax.set_xlabel(self.tr(*xlabel), **self._font_kw)
        self.ax.set_ylabel(self.tr(*ylabel), **self._font_kw)
        self.banner.set_text(provenance.banner(korean=self.korean))
        self.banner.set_color(_LABEL_COLORS[provenance.label])
        self.draw()


class Win(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Motor Vibration - Option B")
        self.resize(1200, 780)
        c = QWidget()
        self.setCentralWidget(c)
        h = QHBoxLayout(c)
        f = QFormLayout()
        h.addLayout(f)
        self.rpm = QSpinBox()
        self.rpm.setRange(60, 30000)
        self.rpm.setValue(1772)
        self.fault = QComboBox()
        self.fault.addItems(["정상", "외륜", "내륜"])
        f.addRow("RPM", self.rpm)
        f.addRow("결함", self.fault)
        # Proxy annular disk for the 3D views (UI in mm, converted to SI before use).
        self.outer_d_mm = self._mm_spin(1.0, 2000.0, 120.0)
        self.inner_d_mm = self._mm_spin(0.1, 2000.0, 34.0)
        self.thickness_mm = self._mm_spin(0.1, 500.0, 12.0)
        self.mesh_size_mm = self._mm_spin(1.0, 100.0, 6.0)
        f.addRow("디스크 외경 [mm]", self.outer_d_mm)
        f.addRow("디스크 내경 [mm]", self.inner_d_mm)
        f.addRow("디스크 두께 [mm]", self.thickness_mm)
        f.addRow("메쉬 크기 [mm]", self.mesh_size_mm)
        self.buttons = {}
        for key, name, fn in [
            ("signal", "신호 분석", self.signal),
            ("ross", "ROSS Campbell (Matplotlib)", self.ross),
            ("mesh", "Gmsh → PyVista 3D", self.mesh),
            ("fem", "scikit-fem 모달 (외팔 판)", self.fem),
            ("disk", "디스크 모달 (Gmsh → FEM → 3D)", self.disk_modal),
        ]:
            b = QPushButton(name)
            b.clicked.connect(fn)
            f.addRow(b)
            self.buttons[key] = b
        self.mode_select = QComboBox()
        self.mode_select.setEnabled(False)
        self.mode_select.currentIndexChanged.connect(self._show_mode)
        f.addRow("표시 모드", self.mode_select)
        self.cancel_button = QPushButton("작업 취소")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_job)
        f.addRow(self.cancel_button)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)  # indeterminate: the engines report no progress
        self.progress.setVisible(False)
        f.addRow(self.progress)
        self.status = QLabel("대기 중")
        self.status.setWordWrap(True)
        f.addRow("작업 상태", self.status)
        self.truth = QLabel()
        self.truth.setWordWrap(True)
        f.addRow("데이터 구분", self.truth)
        self.mesh_info = QLabel("")
        self.mesh_info.setWordWrap(True)
        f.addRow("메쉬 정보", self.mesh_info)
        self.msg = QTextEdit()
        self.msg.setReadOnly(True)
        f.addRow(self.msg)
        self.tabs = QTabWidget()
        h.addWidget(self.tabs, 1)
        self.korean_font = find_korean_font()
        self.plot = Plot(self.korean_font)
        self.tabs.addTab(self.plot, "그래프")
        if not self.plot.korean:
            self.msg.append("한글 글꼴을 찾지 못해 그래프와 3D 텍스트를 영어로 표시합니다.")
        self.pv = None
        self.pv_closed = False
        self.pv_banner: Optional[str] = None
        self.pv_detail = ""
        self.pv_mode_grid = None
        self.modal_result: Optional[ModalResult] = None
        self._modal_provenance: Optional[Provenance] = None
        try:
            from pyvistaqt import QtInteractor

            self.pv = QtInteractor(self.tabs)
            self.tabs.addTab(self.pv.interactor, "PyVista 3D")
        except Exception as e:
            self.msg.append(f"PyVista 3D 사용 불가: {type(e).__name__}: {e}")
        else:
            self._show_pv_guide()
        self.tabs.currentChanged.connect(self._sync_truth_to_tab)
        self._plot_provenance: Optional[Provenance] = None
        self._pv_provenance: Optional[Provenance] = None

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._job_signals = _JobSignals(self)  # lives in the UI thread -> queued delivery
        self._job_signals.succeeded.connect(self._on_job_succeeded)
        self._job_signals.failed.connect(self._on_job_failed)
        self._next_job_id = 0
        self._active: Optional[_ActiveJob] = None
        self.signal()

    @staticmethod
    def _mm_spin(minimum: float, maximum: float, value: float) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setDecimals(1)
        box.setRange(minimum, maximum)
        box.setValue(value)
        return box

    def _disk_inputs(self) -> tuple:
        """(AnnularDiskGeometry, max_element_size_m) in SI; raises ValueError on bad inputs."""
        geometry = AnnularDiskGeometry(
            outer_radius_m=self.outer_d_mm.value() / 2000.0,
            inner_radius_m=self.inner_d_mm.value() / 2000.0,
            thickness_m=self.thickness_mm.value() / 1000.0,
        )
        return geometry, self.mesh_size_mm.value() / 1000.0

    def _read_disk_inputs(self, title: str):
        try:
            geometry, size_m = self._disk_inputs()
        except ValueError as e:
            QMessageBox.critical(self, title, f"입력 오류 - ValueError: {e}")
            return None
        if size_m < SLOW_MESH_SIZE_M:
            self.msg.append(f"[주의] 메쉬 크기 {size_m * 1000:.1f} mm: 계산이 수십 초 이상 걸릴 수 있습니다.")
        return geometry, size_m

    # --- truth labels -------------------------------------------------------
    def _show_truth(self, provenance: Optional[Provenance]) -> None:
        if provenance is None:
            self.truth.setText("")
            return
        self.truth.setText(provenance.banner(korean=True))
        self.truth.setStyleSheet(f"color: {_LABEL_COLORS[provenance.label]}; font-weight: bold;")

    def _sync_truth_to_tab(self, _index: int = -1) -> None:
        on_3d = self.pv is not None and self.tabs.currentWidget() is self.pv.interactor
        self._show_truth(self._pv_provenance if on_3d else self._plot_provenance)

    def _log(self, provenance: Provenance, text: str) -> None:
        self.msg.append(f"[{provenance.label.value}] {text}")

    def _plot_done(self, provenance: Provenance) -> None:
        self._plot_provenance = provenance
        self.tabs.setCurrentWidget(self.plot)
        self._sync_truth_to_tab()

    # --- job control --------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self._active is not None

    def start_job(self, title: str, compute: Callable[[], Any], render: Callable[[Any], None]) -> bool:
        """Run ``compute`` off the UI thread, then ``render(result)`` on it. One job at a time."""
        if self._active is not None:
            self.msg.append(
                f"[작업] '{self._active.title}' 실행 중 - '{title}'은(는) 시작하지 않았습니다. "
                "완료되거나 취소된 뒤 다시 시도하세요."
            )
            return False
        self._next_job_id += 1
        self._active = _ActiveJob(self._next_job_id, title, render)
        self._set_busy_ui(True, f"실행 중: {title}")
        self.msg.append(f"[작업] {title} 시작")
        self._pool.start(_JobRunnable(self._next_job_id, compute, self._job_signals))
        return True

    def cancel_job(self) -> None:
        job = self._active
        if job is None or job.cancelled:
            return
        job.cancelled = True
        self.cancel_button.setEnabled(False)
        self.status.setText(f"취소 요청됨: {job.title} - 진행 중인 라이브러리 호출이 끝나면 결과를 버립니다")
        self.msg.append(f"[작업] {job.title} 취소 요청 (진행 중인 계산은 중단할 수 없어 끝난 뒤 결과를 버립니다)")

    def _set_busy_ui(self, busy: bool, status: str) -> None:
        for key in JOB_KEYS:
            self.buttons[key].setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.progress.setVisible(busy)
        self.status.setText(status)

    def _finish_job(self, job_id: int) -> Optional[_ActiveJob]:
        job = self._active
        if job is None or job.job_id != job_id:
            return None
        self._active = None
        self._set_busy_ui(False, "대기 중")
        return job

    @Slot(int, object)
    def _on_job_succeeded(self, job_id: int, result: Any) -> None:
        job = self._finish_job(job_id)
        if job is None:
            return
        if job.cancelled:
            self.msg.append(f"[작업] {job.title} 취소됨 - 결과를 버렸습니다")
            return
        try:
            job.render(result)
        except Exception as e:
            QMessageBox.critical(self, job.title, f"결과 표시 실패: {type(e).__name__}: {e}")

    @Slot(int, str)
    def _on_job_failed(self, job_id: int, message: str) -> None:
        job = self._finish_job(job_id)
        if job is None:
            return
        if job.cancelled:
            self.msg.append(f"[작업] {job.title} 취소됨 (취소 후 발생한 오류: {message})")
            return
        self.msg.append(f"[작업] {job.title} 실패: {message}")
        QMessageBox.critical(self, job.title, message)

    def closeEvent(self, event) -> None:
        self.cancel_job()
        self._pool.waitForDone()  # a running library call cannot be interrupted
        if self.pv is not None and not self.pv_closed:
            self.pv.close()  # release the VTK render window and its OpenGL context
            self.pv_closed = True
        super().closeEvent(event)

    # --- handlers -----------------------------------------------------------
    def signal(self):
        # Fast (tens of ms): runs synchronously and is allowed while a long job runs.
        try:
            fs_hz = DEFAULT_SAMPLE_RATE_HZ
            _, x, ff = synth(self.rpm.value(), self.fault.currentText(), fs=fs_hz)
            freq_hz, amp = envelope_spectrum(x, fs_hz)
        except Exception as e:
            QMessageBox.critical(self, "신호", f"{type(e).__name__}: {e}")
            return
        p = self.plot
        p.ax.clear()
        p.ax.plot(freq_hz, amp)
        p.ax.set_xlim(0, 500)
        for k in ("1X", "BPFO", "BPFI"):
            p.ax.axvline(ff[k], ls="--", label=k)
        p.ax.legend()
        p.finish(SYNTHETIC_SIGNAL, ("포락선 스펙트럼", "Envelope spectrum"), ("주파수 [Hz]", "Frequency [Hz]"), ("진폭 [-]", "Amplitude [-]"))
        self._plot_done(SYNTHETIC_SIGNAL)
        self._log(SYNTHETIC_SIGNAL, "결함 주파수 [Hz]: " + ", ".join(f"{k}={float(v):.2f}" for k, v in ff.items()))

    def ross(self):
        self.start_job("ROSS Campbell", lambda: campbell_numeric(), self._render_campbell)

    def mesh(self):
        if self.pv is None:
            QMessageBox.critical(self, "3D", "RuntimeError: PyVistaQt를 사용할 수 없습니다.")
            return
        inputs = self._read_disk_inputs("Gmsh 3D")
        if inputs is None:
            return
        geometry, size_m = inputs
        self.start_job(
            "Gmsh 3D",
            lambda: mesh_annular_disk(geometry, max_element_size_m=size_m),
            lambda tet: self._render_mesh(tet, size_m),
        )

    def fem(self):
        geometry = BoxCantilever()
        self.start_job(
            "scikit-fem 모달",
            lambda: cantilever_modes(geometry, ALUMINIUM_NOMINAL, n_modes=N_MODES),
            lambda result: self._render_modal(
                result, MODAL_PROVENANCE, ("scikit-fem 3D 모달 (외팔 판)", "scikit-fem 3D modal (cantilever plate)"), None
            ),
        )

    def disk_modal(self):
        inputs = self._read_disk_inputs("디스크 모달")
        if inputs is None:
            return
        geometry, size_m = inputs

        def compute() -> ModalResult:
            tet = mesh_annular_disk(geometry, max_element_size_m=size_m)
            return bore_clamped_modes(
                tet.points_m, tet.tetrahedra, geometry.inner_radius_m, ALUMINIUM_NOMINAL, n_modes=N_MODES
            )

        self.start_job(
            "디스크 모달",
            compute,
            lambda result: self._render_modal(
                result, BORE_MODAL_PROVENANCE, ("디스크 모달 (내경 고정)", "Disk modal (bore clamped)"), size_m
            ),
        )

    # --- renderers (UI thread) ----------------------------------------------
    def _render_campbell(self, result) -> None:
        speed_rpm, whirl_rpm = result
        p = self.plot
        p.ax.clear()
        for i in range(whirl_rpm.shape[1]):
            p.ax.plot(speed_rpm, whirl_rpm[:, i], label=f"Mode {i + 1}")
        p.ax.grid()
        p.ax.legend()
        p.finish(
            CAMPBELL_PROVENANCE,
            ("ROSS Campbell 선도 (Matplotlib 렌더링)", "ROSS Campbell diagram (Matplotlib rendering)"),
            ("속도 [rpm]", "Speed [rpm]"),
            ("감쇠 선회 주파수 [rpm]", "Damped whirl frequency [rpm]"),
        )
        self._plot_done(CAMPBELL_PROVENANCE)
        self._log(CAMPBELL_PROVENANCE, f"Campbell: {whirl_rpm.shape[0]} speeds x {whirl_rpm.shape[1]} modes")

    def _render_mesh(self, tet: TetMesh, size_m: float) -> None:
        import pyvista as pv

        g = pv.UnstructuredGrid({pv.CellType.TETRA: tet.tetrahedra}, tet.points_m)
        self._clear_modal_view()
        self.pv.clear()
        self.pv.add_mesh(g, show_edges=True, color="lightsteelblue")
        self.pv.add_axes()
        self._set_pv_overlay(MESH_PROVENANCE)
        self._show_mesh_info(tet.points_m, tet.tetrahedra, size_m)
        self._show_3d()
        self._log(MESH_PROVENANCE, f"Gmsh: {len(tet.points_m)} nodes, {len(tet.tetrahedra)} tets")

    def _render_modal(self, result: ModalResult, provenance: Provenance, title: tuple, size_m: Optional[float]) -> None:
        hz = result.frequencies_hz
        p = self.plot
        p.ax.clear()
        p.ax.bar(range(1, len(hz) + 1), hz)
        p.finish(provenance, title, ("모드", "Mode"), ("고유진동수 [Hz]", "Natural frequency [Hz]"))
        self._plot_done(provenance)
        self._log(provenance, "FEM [Hz]: " + ", ".join(f"{v:.1f}" for v in hz))
        if self.pv is None:
            return
        self._clear_modal_view()
        self.modal_result = result
        self._modal_provenance = provenance
        self.mode_select.blockSignals(True)
        self.mode_select.addItems([f"모드 {i + 1}: {f:.1f} Hz" for i, f in enumerate(hz)])
        self.mode_select.setCurrentIndex(0)
        self.mode_select.blockSignals(False)
        self.mode_select.setEnabled(True)
        self._show_mesh_info(result.points_m, result.tetrahedra, size_m)
        self._show_mode(0)
        self._show_3d()

    def _show_mode(self, index: int) -> None:
        """Draw mode ``index`` from the stored result (no recomputation)."""
        result, provenance = self.modal_result, self._modal_provenance
        if self.pv is None or result is None or provenance is None or not 0 <= index < len(result.frequencies_hz):
            return
        import pyvista as pv

        shape = result.mode_shapes[index]
        grid = pv.UnstructuredGrid({pv.CellType.TETRA: result.tetrahedra}, result.points_m)
        grid.point_data["u"] = shape
        grid.point_data["|u|"] = np.linalg.norm(shape, axis=1)  # display colour only
        part_size_m = float(np.ptp(result.points_m, axis=0).max())
        warped = grid.warp_by_vector("u", factor=MODE_SHAPE_DISPLAY_FRACTION * part_size_m)
        self.pv.clear()
        self.pv.add_mesh(grid, style="wireframe", color="gray", opacity=0.15)
        self.pv.add_mesh(
            warped,
            scalars="|u|",
            clim=[0.0, 1.0],
            cmap="viridis",
            scalar_bar_args={"title": "normalized displacement [-]"},
        )
        self.pv.add_axes()
        pct = round(MODE_SHAPE_DISPLAY_FRACTION * 100)
        f_hz = result.frequencies_hz[index]
        if self.korean_font is not None:
            detail = f"모드 {index + 1}: {f_hz:.1f} Hz - 변형 크기는 임의 (최대 변위를 부품 크기의 {pct}%로 표시)"
        else:
            detail = f"Mode {index + 1}: {f_hz:.1f} Hz - shape scale arbitrary (peak drawn as {pct}% of part size)"
        self._set_pv_overlay(provenance, detail)
        self.pv_mode_grid = warped
        self.pv.render()
        self._sync_truth_to_tab()

    # --- 3D helpers (UI thread) ---------------------------------------------
    def _show_pv_guide(self) -> None:
        korean = self.korean_font is not None
        guide = (
            "3D 보기: 'Gmsh → PyVista 3D'(메쉬) 또는 '모달' 버튼(모드 형상)을 실행하세요."
            if korean
            else "3D view: run 'Gmsh -> PyVista 3D' (mesh) or a modal button (mode shapes)."
        )
        self.pv.clear()
        add_overlay_text(self.pv, guide, name="truth_label", font_file=self.korean_font, color="dimgray")
        self.pv_banner = vtk_overlay_text(guide)

    def _set_pv_overlay(self, provenance: Provenance, detail: str = "") -> None:
        korean = self.korean_font is not None
        banner = provenance.banner(korean=korean)
        color = _LABEL_COLORS[provenance.label]
        add_overlay_text(self.pv, banner, name="truth_label", font_file=self.korean_font, color=color)
        if detail:
            add_overlay_text(self.pv, detail, name="detail", font_file=self.korean_font, position=(0.01, 0.91))
        self.pv_banner = vtk_overlay_text(banner)
        self.pv_detail = vtk_overlay_text(detail)
        self._pv_provenance = provenance

    def _clear_modal_view(self) -> None:
        self.modal_result = None
        self._modal_provenance = None
        self.pv_mode_grid = None
        self.pv_detail = ""
        self.mode_select.blockSignals(True)
        self.mode_select.clear()
        self.mode_select.blockSignals(False)
        self.mode_select.setEnabled(False)

    def _show_mesh_info(self, points_m, tetrahedra, size_m: Optional[float]) -> None:
        quality = tet_radius_ratio(points_m, tetrahedra)
        size = f", 메쉬 크기 {size_m * 1000:.1f} mm" if size_m is not None else ""
        self.mesh_info.setText(
            f"절점 {len(points_m)}개, 사면체 {len(tetrahedra)}개{size}; "
            f"품질(반경비, 1=정사면체) 최소 {quality.min():.2f} / 중앙값 {np.median(quality):.2f}"
        )

    def _show_3d(self) -> None:
        self.pv.reset_camera()
        self.tabs.setCurrentWidget(self.pv.interactor)
        self._sync_truth_to_tab()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = Win()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
