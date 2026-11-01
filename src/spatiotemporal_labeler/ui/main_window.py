from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QKeyEvent,
    QKeySequence,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QColorDialog,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QSlider,
    QScrollArea,
    QSplitter,
    QSizePolicy,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from spatiotemporal_labeler.i18n import translate
from spatiotemporal_labeler.io import (
    SUPPORTED_IMAGE_SUFFIXES,
    Sequence4D,
    is_supported_image_path,
)
from spatiotemporal_labeler.model import (
    EditCommand,
    LabelDefinition,
    build_edit_command,
    capture_frames,
    default_label,
    labels_from_sequence,
    restore_frames,
    store_labels,
)
from spatiotemporal_labeler.tools import (
    CardiacPhaseFrames,
    GLOBAL_METHODS,
    apply_disk,
    apply_label_morphology,
    apply_label_morphology_4d,
    apply_square,
    automatic_thresholds,
    build_threshold_mask,
    fill_polygon,
    finite_intensity_range,
    RegionGrowConfig,
    grow_region_4d,
    detect_cardiac_phases,
    interpolate_label_frames,
    interpolate_label_keyframes,
    keyframe_intermediate_frames,
    polygon_selection,
    raster_line,
    strongest_signal_frame,
    transform_selected_labels,
)

from .icons import tool_icon
from .frame_mapping_dialog import FrameMappingDialog
from .frame_labels import (
    FRAME_LABEL_DEFAULT_COLOR,
    PHASE_LABEL_COLORS,
    FrameLabel,
    FrameLabelTimeline,
)
from .image_strip import ImagePreviewStrip
from .import_dialog import ImportSelectionDialog
from .interpolation_panel import InterpolationPanel
from .label_panel import LabelPanel
from .lasso_panel import LassoPanel
from .morphology_panel import MorphologyPanel
from .region_grow_panel import RegionGrowPanel
from .render_settings import RenderSettings
from .orientation_settings import OrientationSettings
from .settings_dialog import DEFAULT_SHORTCUTS, SettingsDialog
from .slice_view import SliceView, TemporalView
from .threshold_panel import ThresholdPanel
from .viewer_3d import Mask3DViewer
from .window_level_panel import WindowLevelPanel
from .streamline_jobs import StreamlineController
from .streamline_panel import StreamlinePanel


PLANE_AXES = {"X-Y": (0, 1, 2), "X-Z": (0, 2, 1), "Y-Z": (1, 2, 0)}
TEMPORAL_AXES = {"X-T": 0, "Y-T": 1, "Z-T": 2}
AXIS_NAMES = ("X", "Y", "Z", "T")
MEDICAL_IMAGE_FILTER = (
    f"Medical images ({' '.join('*' + suffix for suffix in SUPPORTED_IMAGE_SUFFIXES)})"
)
MASK_NAME_TOKENS = ("seg", "mask", "label")
MAX_GROW_STROKE_SEEDS = 500_000
TEMPORAL_TIME_STRETCHES = (1.0, 2.0, 4.0)


@dataclass
class PendingContour:
    mask: Sequence4D
    plane: str
    context: tuple[int, ...]
    frames: tuple[int, ...]
    before: np.ndarray
    focus_frame: int
    points: list[tuple[int, int]]
    label_value: int
    ignore_threshold: bool = False
    threshold_frame: int | None = None


@dataclass
class FrameLabelEditCommand:
    """Undoable metadata change for one timeline frame marker."""

    window: "MainWindow"
    image: Sequence4D
    frame: int
    before: FrameLabel | None
    after: FrameLabel | None
    global_scope: bool = False

    def _apply(self, value: FrameLabel | None) -> None:
        self.window._set_frame_label_value(
            self.image, self.frame, value, global_scope=self.global_scope
        )

    def undo(self) -> None:
        self._apply(self.before)

    def redo(self) -> None:
        self._apply(self.after)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.settings = QSettings()
        self.language = "en"
        self.shortcuts = {
            key: str(self.settings.value(f"shortcuts/{key}", value))
            for key, value in DEFAULT_SHORTCUTS.items()
        }
        render_defaults = RenderSettings().as_dict()
        self.render_settings = RenderSettings.normalized(
            {
                key: self.settings.value(f"render3d/{key}", value)
                for key, value in render_defaults.items()
            }
        )
        self.orientation_settings = OrientationSettings.normalized(
            {
                key: self.settings.value(f"view_orientation/{key}", value)
                for key, value in OrientationSettings().as_dict().items()
            }
        )
        self.resize(1680, 960)
        self.setMinimumSize(1120, 700)
        self.setAcceptDrops(True)
        self.images: list[Sequence4D] = []
        self.masks: list[Sequence4D] = []
        self.cursor = [0, 0, 0, 0]
        self._cursor_initialized = False
        self._last_active_image: Sequence4D | None = None
        self.tool = "brush"
        self.active_label_value = 1
        self._levels = (0.0, 1.0)
        self._image_value_range = (0.0, 1.0)
        self._temporal_time_stretch = self._normalize_temporal_time_stretch(
            self.settings.value("temporal/time_stretch", 1.0)
        )
        self._image_levels: dict[int, tuple[float, float]] = {}
        self._image_ranges: dict[int, tuple[float, float]] = {}
        self._threshold_cache: np.ndarray | None = None
        self._threshold_signature: tuple[object, ...] | None = None
        self._threshold_frame_cache: dict[int, np.ndarray] = {}
        self._threshold_frame_signature: tuple[object, ...] | None = None
        self._applied_threshold_mask: np.ndarray | None = None
        self._applied_threshold_image: Sequence4D | None = None
        self._applied_threshold_visible = True
        self._applied_threshold_opacity = 1.0
        self._global_label_opacity = float(
            np.clip(float(self.settings.value("labels/global_opacity", 1.0)), 0.0, 1.0)
        )
        self._render_3d_opacity = float(
            np.clip(float(self.settings.value("render3d/opacity", 1.0)), 0.0, 1.0)
        )
        self._all_frames_held = False
        self._picker_held = False
        self._threshold_bypass_held = False
        self._all_frames_bypass_held = False
        self._all_frames_current_threshold_held = False
        self._edit_mode_shortcuts_used_for_stroke: set[str] = set()
        self._updating_edit_modes = False
        self._labels_hidden_held = False
        self._hover_status_context: tuple[str, int, int] | None = None
        self._stroke_ignore_threshold = False
        self._stroke_threshold_frame: int | None = None
        self._maximized_plane: str | None = None
        self._last_clicked_slice_plane: str | None = None
        self._mask_labels: dict[int, dict[int, LabelDefinition]] = {}
        self._stroke_before: np.ndarray | None = None
        self._stroke_mask: Sequence4D | None = None
        self._stroke_frame = 0
        self._stroke_frames: tuple[int, ...] = ()
        self._stroke_context: tuple[int, ...] = ()
        self._stroke_bounds: tuple[slice, slice, slice] | None = None
        self._stroke_snapshot_bounds: tuple[slice, slice, slice] | None = None
        self._stroke_tool = "brush"
        self._stroke_label_value = 1
        self._grow_stroke_seeds: set[tuple[int, int, int, int]] = set()
        self._grow_stroke_last_point: tuple[int, int] | None = None
        self._grow_stroke_diameter_mm = 0.0
        self._grow_stroke_shape = "round"
        self._grow_stroke_seed_limit_exceeded = False
        self._grow_stroke_preview: np.ndarray | None = None
        self._grow_stroke_preview_plane: str | None = None
        self._grow_stroke_threshold_selection: np.ndarray | None = None
        self._grow_footprint_offset_cache: dict[
            tuple[str, str, float, tuple[float, float]], np.ndarray
        ] = {}
        self._tool_before_grow = "brush"
        self._contour: list[tuple[int, int]] = []
        self._pending_contour: PendingContour | None = None
        self._last_lasso_plane: str | None = None
        self._lasso_3d_mask: Sequence4D | None = None
        self._lasso_3d_frames: tuple[int, ...] = ()
        self._lasso_3d_before: np.ndarray | None = None
        self._lasso_3d_focus_frame = 0
        self._lasso_3d_ignore_threshold = False
        self._lasso_3d_threshold_frame: int | None = None
        self._undo_stack: list[EditCommand] = []
        self._redo_stack: list[EditCommand] = []
        self._cardiac_phases: dict[int, CardiacPhaseFrames | None] = {}
        self._frame_labels: dict[int, dict[int, FrameLabel]] = {}
        # Manual timeline flags are application-global: pressing K once keeps
        # the marker visible when switching between loaded image sequences.
        # Automatically detected cardiac phase labels remain per-image.
        self._global_frame_labels: dict[int, FrameLabel] = {}
        self._copied_frame: np.ndarray | None = None
        self._copied_frame_mask: Sequence4D | None = None
        self._copied_frame_index: int | None = None
        self._copied_frame_scope = str(
            self.settings.value("frame_copy/scope", "all")
        )
        if self._copied_frame_scope not in {"all", "active"}:
            self._copied_frame_scope = "all"
        self._copied_frame_label_value: int | None = None
        self.streamlines = StreamlineController(self)
        self._streamline_dirty = True
        self._streamline_visible = str(self.settings.value("streamlines/visible", True)).lower() not in {"false", "0"}
        self._streamline_mask_revision = 0
        self._streamline_timer = QTimer(self)
        self._streamline_timer.setSingleShot(True)
        self._streamline_timer.setInterval(300)
        self._streamline_timer.timeout.connect(self._compute_streamlines)
        self.streamlines.framesChanged.connect(self._refresh_streamline_overlays)
        self._build_ui()
        self.streamlines.progressChanged.connect(self.streamline_panel.set_progress)
        self._apply_orientation_settings(self.orientation_settings, render=False)
        self.viewer_3d.set_render_settings(self.render_settings, render=False)
        self._build_actions()
        self._apply_style()
        self._set_language(self.language)
        self._apply_shortcuts()
        application = QApplication.instance()
        if application is not None:
            application.installEventFilter(self)
        self._update_enabled_state()

    def _tr(self, key: str, **values: object) -> str:
        return translate(self.language, key, **values)

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(7)

        source_bar = QHBoxLayout()
        self.image_source_label = QLabel()
        source_bar.addWidget(self.image_source_label)
        self.image_combo = QComboBox()
        self.image_combo.setMinimumWidth(230)
        self.image_combo.currentIndexChanged.connect(self._active_image_changed)
        source_bar.addWidget(self.image_combo, 1)
        source_bar.addSpacing(12)
        self.mask_source_label = QLabel()
        source_bar.addWidget(self.mask_source_label)
        self.mask_combo = QComboBox()
        self.mask_combo.setMinimumWidth(230)
        self.mask_combo.currentIndexChanged.connect(self._active_mask_changed)
        source_bar.addWidget(self.mask_combo, 1)
        root_layout.addLayout(source_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.label_panel = LabelPanel()
        self.label_panel.labelSelected.connect(self._label_selected)
        self.label_panel.visibilityChanged.connect(self._label_visibility_changed)
        self.label_panel.addRequested.connect(self._add_label)
        self.label_panel.deleteRequested.connect(self._delete_label)
        self.label_panel.renameRequested.connect(self._rename_label)
        self.label_panel.colorRequested.connect(self._change_label_color)
        self.label_panel.opacityChanged.connect(self._label_opacity_changed)
        self.label_panel.thresholdVisibilityChanged.connect(
            self._threshold_visibility_changed
        )
        self.label_panel.thresholdDeleteRequested.connect(self._delete_threshold_mask)
        self.label_panel.thresholdCreateLabelRequested.connect(self._create_label_from_threshold)
        self.label_panel.thresholdOpacityChanged.connect(
            self._threshold_opacity_changed
        )
        self.label_panel.globalOpacityChanged.connect(self._global_opacity_changed)
        self.label_panel.streamlineVisibilityChanged.connect(self._streamline_visibility_changed)
        self.label_panel.streamlineOpacityChanged.connect(self._streamline_opacity_changed)
        self.label_panel.set_global_opacity(self._global_label_opacity)
        splitter.addWidget(self.label_panel)

        slices = QWidget()
        slices_layout = QHBoxLayout(slices)
        slices_layout.setContentsMargins(0, 0, 0, 0)
        slices_layout.setSpacing(0)
        self.preview_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.preview_splitter.setChildrenCollapsible(False)
        slices_layout.addWidget(self.preview_splitter)
        self.view_grid = QWidget()
        grid = QGridLayout(self.view_grid)
        self.view_grid_layout = grid
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(5)
        self.slice_views = {plane: SliceView(plane) for plane in ("X-Y", "X-Z", "Y-Z")}
        grid.addWidget(self.slice_views["X-Y"], 0, 0)
        grid.addWidget(self.slice_views["X-Z"], 0, 1)
        grid.addWidget(self.slice_views["Y-Z"], 1, 0)

        self.temporal_panel = QWidget()
        self.temporal_panel.setObjectName("temporalPanel")
        temporal_layout = QVBoxLayout(self.temporal_panel)
        temporal_layout.setContentsMargins(0, 0, 0, 0)
        temporal_layout.setSpacing(0)
        temporal_header = QHBoxLayout()
        temporal_header.setContentsMargins(7, 4, 7, 4)
        self.temporal_header_label = QLabel()
        temporal_header.addWidget(self.temporal_header_label)
        temporal_header.addStretch()
        self.temporal_mode = QComboBox()
        self.temporal_mode.addItems(["X-T", "Y-T", "Z-T"])
        self.temporal_mode.currentIndexChanged.connect(self._temporal_mode_changed)
        temporal_header.addWidget(self.temporal_mode)
        self.temporal_stretch_button = QToolButton()
        self.temporal_stretch_button.setIcon(tool_icon("stretch", "#53666a"))
        self.temporal_stretch_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonIconOnly
        )
        self.temporal_stretch_button.clicked.connect(self._cycle_temporal_time_stretch)
        temporal_header.addWidget(self.temporal_stretch_button)
        temporal_layout.addLayout(temporal_header)
        self.temporal_view = TemporalView()
        self.temporal_view.set_time_stretch(self._temporal_time_stretch)
        self.temporal_view.strokeStarted.connect(self._stroke_started)
        self.temporal_view.strokeMoved.connect(self._stroke_moved)
        self.temporal_view.strokeFinished.connect(self._stroke_finished)
        self.temporal_view.cursorRequested.connect(self._temporal_cursor_requested)
        self.temporal_view.viewDoubleClicked.connect(self._view_double_clicked)
        self.temporal_view.brushSizeStepRequested.connect(self._adjust_brush_size)
        self.temporal_view.hoverMoved.connect(self._view_hovered)
        self.temporal_view.windowLevelDragged.connect(self._adjust_window_level)
        temporal_layout.addWidget(self.temporal_view, 1)
        grid.addWidget(self.temporal_panel, 1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self.preview_splitter.addWidget(self.view_grid)
        self.image_previews = ImagePreviewStrip()
        self.image_previews.imageActivated.connect(self.image_combo.setCurrentIndex)
        self.image_previews.imageLevelsChanged.connect(self._preview_levels_changed)
        self.image_previews.collapsedChanged.connect(self._image_previews_collapsed)
        self.image_previews.planeChanged.connect(self._preview_plane_changed)
        self.image_previews.hide()
        self.preview_splitter.addWidget(self.image_previews)
        self.preview_splitter.setStretchFactor(0, 1)
        self.preview_splitter.setStretchFactor(1, 0)
        self.preview_splitter.setSizes([780, 190])
        splitter.addWidget(slices)

        render_panel = QWidget()
        render_layout = QVBoxLayout(render_panel)
        render_layout.setContentsMargins(0, 0, 0, 0)
        render_layout.setSpacing(0)
        render_header = QWidget()
        render_header.setObjectName("viewerHeader")
        render_header_layout = QHBoxLayout(render_header)
        render_header_layout.setContentsMargins(10, 4, 8, 4)
        self.render_title = QLabel()
        self.render_title.setObjectName("viewerTitle")
        render_header_layout.addWidget(self.render_title)
        render_header_layout.addStretch()
        self.render_toggle = QCheckBox()
        self.render_toggle.setChecked(True)
        self.render_toggle.toggled.connect(self._rendering_toggled)
        render_header_layout.addWidget(self.render_toggle)
        self.render_opacity_label = QLabel()
        self.render_opacity_label.setObjectName("viewerOpacity")
        render_header_layout.addWidget(self.render_opacity_label)
        self.render_opacity = QSlider(Qt.Orientation.Horizontal)
        self.render_opacity.setRange(0, 100)
        self.render_opacity.setValue(round(self._render_3d_opacity * 100.0))
        self.render_opacity.setMinimumWidth(96)
        self.render_opacity.setMaximumWidth(132)
        self.render_opacity.valueChanged.connect(self._render_3d_opacity_changed)
        render_header_layout.addWidget(self.render_opacity)
        render_layout.addWidget(render_header)
        self.viewer_3d = Mask3DViewer()
        self.viewer_3d.lassoStarted.connect(self._lasso_3d_started)
        self.viewer_3d.lassoFinished.connect(self._lasso_3d_finished)
        self.viewer_3d.renderFailed.connect(self._render_failed)
        self.viewer_3d.set_surface_opacity(self._render_3d_opacity, render=False)
        render_layout.addWidget(self.viewer_3d, 1)
        splitter.addWidget(render_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 2)
        splitter.setStretchFactor(2, 1)
        splitter.setSizes([205, 980, 485])
        root_layout.addWidget(splitter, 1)

        navigation = QVBoxLayout()
        navigation_controls = QHBoxLayout()
        self.slider_axis_label = QLabel()
        navigation_controls.addWidget(self.slider_axis_label)
        self.slider_axis = QComboBox()
        self.slider_axis.addItem("T Time", 3)
        self.slider_axis.addItem("X", 0)
        self.slider_axis.addItem("Y", 1)
        self.slider_axis.addItem("Z", 2)
        self.slider_axis.currentIndexChanged.connect(self._slider_axis_changed)
        navigation_controls.addWidget(self.slider_axis)
        slider_column = QVBoxLayout()
        slider_column.setContentsMargins(0, 0, 0, 0)
        slider_column.setSpacing(0)
        navigation_controls.addLayout(slider_column, 1)
        self.axis_slider = QSlider(Qt.Orientation.Horizontal)
        self.axis_slider.setRange(0, 0)
        self.axis_slider.setTracking(True)
        self.axis_slider.valueChanged.connect(self._slider_value_changed)
        slider_column.addWidget(self.axis_slider)
        self.slider_value_label = QLabel("T 0 / 0")
        self.slider_value_label.setMinimumWidth(100)
        navigation_controls.addWidget(self.slider_value_label)
        edit_mode_controls = QHBoxLayout()
        edit_mode_controls.addStretch()
        self.all_frames_toggle = QCheckBox()
        edit_mode_controls.addWidget(self.all_frames_toggle)
        self.threshold_bypass_toggle = QCheckBox()
        edit_mode_controls.addWidget(self.threshold_bypass_toggle)
        self.all_frames_bypass_toggle = QCheckBox()
        edit_mode_controls.addWidget(self.all_frames_bypass_toggle)
        self.all_frames_current_threshold_toggle = QCheckBox()
        edit_mode_controls.addWidget(self.all_frames_current_threshold_toggle)
        self._edit_mode_toggles = {
            "all_frames": self.all_frames_toggle,
            "threshold_bypass": self.threshold_bypass_toggle,
            "all_frames_bypass": self.all_frames_bypass_toggle,
            "all_frames_current_threshold": self.all_frames_current_threshold_toggle,
        }
        for mode, toggle in self._edit_mode_toggles.items():
            toggle.toggled.connect(
                lambda enabled, mode_key=mode: self._edit_mode_toggled(mode_key, enabled)
            )
        navigation.addLayout(navigation_controls)
        navigation.addLayout(edit_mode_controls)
        self.frame_label_timeline = FrameLabelTimeline()
        self.frame_label_timeline.set_slider(self.axis_slider)
        self.frame_label_timeline.labelClicked.connect(self._frame_label_clicked)
        self.frame_label_timeline.labelContextRequested.connect(
            self._frame_label_context_requested
        )
        slider_column.addWidget(self.frame_label_timeline)
        root_layout.addLayout(navigation)

        for view in self.slice_views.values():
            view.viewActivated.connect(self._slice_view_activated)
            view.strokeStarted.connect(self._stroke_started)
            view.strokeMoved.connect(self._stroke_moved)
            view.strokeFinished.connect(self._stroke_finished)
            view.navigateRequested.connect(self._navigate_in_plane)
            view.viewDoubleClicked.connect(self._view_double_clicked)
            view.sliceStepRequested.connect(self._step_slice)
            view.locatorDragged.connect(self._spatial_axis_requested)
            view.brushSizeStepRequested.connect(self._adjust_brush_size)
            view.hoverMoved.connect(self._view_hovered)
            view.windowLevelDragged.connect(self._adjust_window_level)
        self.setCentralWidget(root)
        self.cursor_status = QLabel()
        self.cursor_status.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.cursor_status.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.statusBar().addPermanentWidget(self.cursor_status, 1)

        self.threshold_dock = QDockWidget(self)
        self.threshold_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.threshold_panel = ThresholdPanel()
        self.threshold_panel.changed.connect(self._threshold_changed)
        self.threshold_panel.methodChanged.connect(self._threshold_method_changed)
        self.threshold_panel.applyRequested.connect(self._apply_threshold_mask)
        self.threshold_dock.setWidget(self.threshold_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.threshold_dock)
        self.threshold_dock.hide()

        self.grow_dock = QDockWidget(self)
        self.grow_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.grow_panel = RegionGrowPanel()
        self.grow_dock.setWidget(self.grow_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.grow_dock)
        self.grow_dock.hide()

        self.lasso_dock = QDockWidget(self)
        self.lasso_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.lasso_panel = LassoPanel()
        self.lasso_dock.setWidget(self.lasso_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.lasso_dock)
        self.lasso_dock.hide()

        self.morphology_dock = QDockWidget(self)
        self.morphology_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.morphology_panel = MorphologyPanel()
        self.morphology_panel.applyRequested.connect(self._apply_morphology)
        self.morphology_dock.setWidget(self.morphology_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.morphology_dock)
        self.morphology_dock.hide()

        self.interpolation_dock = QDockWidget(self)
        self.interpolation_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.interpolation_panel = InterpolationPanel()
        self.interpolation_panel.applyRequested.connect(self._apply_interpolation)
        self.interpolation_panel.addCurrentRequested.connect(
            self._add_current_interpolation_keyframe
        )
        self.interpolation_dock.setWidget(self.interpolation_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.interpolation_dock)
        self.interpolation_dock.hide()

        self.display_dock = QDockWidget(self)
        self.display_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.window_level_panel = WindowLevelPanel()
        self.window_level_panel.changed.connect(self._window_level_changed)
        self.display_dock.setWidget(self.window_level_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.display_dock)
        self.display_dock.hide()
        self.tabifyDockWidget(self.threshold_dock, self.grow_dock)
        self.tabifyDockWidget(self.grow_dock, self.lasso_dock)
        self.tabifyDockWidget(self.lasso_dock, self.morphology_dock)
        self.tabifyDockWidget(self.morphology_dock, self.interpolation_dock)
        self.tabifyDockWidget(self.interpolation_dock, self.display_dock)

        self.streamline_dock = QDockWidget(self)
        self.streamline_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.streamline_panel = StreamlinePanel(self.settings)
        self.streamline_panel.computationChanged.connect(self._streamline_parameters_changed)
        self.streamline_panel.displayChanged.connect(self._refresh_streamline_overlays)
        self.streamline_panel.modeChanged.connect(self._streamline_mode_changed)
        self.streamline_panel.recalculateRequested.connect(lambda: self._compute_streamlines(force=True))
        self.streamline_panel.clearRequested.connect(self._clear_streamline_cache)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.streamline_panel)
        self.streamline_dock.setWidget(scroll)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.streamline_dock)
        self.tabifyDockWidget(self.display_dock, self.streamline_dock)
        self.streamline_dock.hide()
        self._streamline_dock_sized = False
        def size_streamline_dock(visible: bool) -> None:
            if visible and not self._streamline_dock_sized:
                self._streamline_dock_sized = True
                self.resizeDocks([self.streamline_dock], [360], Qt.Orientation.Horizontal)
        self.streamline_dock.visibilityChanged.connect(size_streamline_dock)


    def _build_actions(self) -> None:
        self.toolbar = QToolBar()
        self.toolbar.setMovable(False)
        self.toolbar.setIconSize(QSize(20, 20))
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(self.toolbar)
        self.import_action = QAction(tool_icon("import", "#147b86"), "", self)
        self.import_action.triggered.connect(self.open_import_dialog)
        self.toolbar.addAction(self.import_action)
        self.new_mask_action = QAction(tool_icon("new", "#147b86"), "", self)
        self.new_mask_action.triggered.connect(self.new_mask)
        self.toolbar.addAction(self.new_mask_action)
        self.save_action = QAction(
            tool_icon("save", "#147b86"), "", self
        )
        self.save_action.setShortcut(QKeySequence.StandardKey.Save)
        self.save_action.triggered.connect(self.save_mask)
        self.toolbar.addAction(self.save_action)
        self.save_as_action = QAction(tool_icon("save_as", "#147b86"), "", self)
        self.save_as_action.setShortcut(QKeySequence.StandardKey.SaveAs)
        self.save_as_action.triggered.connect(lambda: self.save_mask(save_as=True))
        self.toolbar.addAction(self.save_as_action)
        self.close_all_action = QAction("", self)
        self.close_all_action.setShortcut(QKeySequence("Ctrl+W"))
        self.close_all_action.triggered.connect(self.close_all_files)
        self.toolbar.addSeparator()

        self.undo_action = QAction(
            tool_icon("undo", "#53666a"), "", self
        )
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self.undo_action.triggered.connect(self.undo)
        self.toolbar.addAction(self.undo_action)
        self.redo_action = QAction(
            tool_icon("redo", "#53666a"), "", self
        )
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.redo_action.triggered.connect(self.redo)
        self.toolbar.addAction(self.redo_action)
        self.toolbar.addSeparator()
        self.copy_frame_action = QAction(tool_icon("copy", "#53666a"), "", self)
        self.copy_frame_action.triggered.connect(self._copy_current_frame)
        self.toolbar.addAction(self.copy_frame_action)
        self.paste_frame_action = QAction(tool_icon("paste", "#53666a"), "", self)
        self.paste_frame_action.triggered.connect(self._paste_copied_frame)
        self.toolbar.addAction(self.paste_frame_action)
        self.frame_scope_menu = QMenu(self)
        self.frame_scope_group = QActionGroup(self)
        self.frame_scope_group.setExclusive(True)
        self.frame_scope_actions: dict[str, QAction] = {}
        for scope in ("all", "active"):
            action = QAction("", self, checkable=True)
            action.setData(scope)
            action.triggered.connect(
                lambda checked, value=scope: self._set_frame_copy_scope(value)
                if checked
                else None
            )
            self.frame_scope_group.addAction(action)
            self.frame_scope_menu.addAction(action)
            self.frame_scope_actions[scope] = action
        self.frame_scope_button = QToolButton()
        self.frame_scope_button.setIcon(tool_icon("labels", "#53666a"))
        self.frame_scope_button.setMenu(self.frame_scope_menu)
        self.frame_scope_button.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.frame_scope_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonIconOnly
        )
        self.toolbar.addWidget(self.frame_scope_button)
        self.copy_previous_frame_action = QAction(
            tool_icon("copy_previous", "#53666a"), "", self
        )
        self.copy_previous_frame_action.triggered.connect(
            lambda: self._copy_adjacent_frame(-1)
        )
        self.toolbar.addAction(self.copy_previous_frame_action)
        self.copy_next_frame_action = QAction(
            tool_icon("copy_next", "#53666a"), "", self
        )
        self.copy_next_frame_action.triggered.connect(
            lambda: self._copy_adjacent_frame(1)
        )
        self.toolbar.addAction(self.copy_next_frame_action)
        self.toolbar.addSeparator()

        tool_group = QActionGroup(self)
        tool_group.setExclusive(True)
        self.tool_actions: dict[str, QAction] = {}
        for key in (
            "brush",
            "eraser",
            "lasso",
            "contour",
            "picker",
            "grow",
        ):
            action = QAction("", self, checkable=True)
            icon_color = {
                "brush": "#087f8c",
                "eraser": "#d95252",
                "lasso": "#b66a15",
                "contour": "#b77a00",
                "picker": "#7259b8",
                "grow": "#25834f",
            }[key]
            action.setIcon(tool_icon(key, icon_color))
            action.triggered.connect(
                lambda checked, name=key: self._tool_action_triggered(name, checked)
            )
            tool_group.addAction(action)
            self.toolbar.addAction(action)
            self.tool_actions[key] = action
        self.tool_actions["brush"].setChecked(True)

        self.toolbar.addSeparator()
        self.threshold_mask_action = self.threshold_dock.toggleViewAction()
        self.threshold_mask_action.setIcon(tool_icon("threshold", "#168894"))
        self.threshold_dock.visibilityChanged.connect(
            lambda _visible: self.refresh_views()
        )
        self.threshold_button = QToolButton()
        self.threshold_button.setDefaultAction(self.threshold_mask_action)
        self.threshold_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.toolbar.addWidget(self.threshold_button)
        self.morphology_action = self.morphology_dock.toggleViewAction()
        self.morphology_action.setIcon(tool_icon("morphology", "#8a6418"))
        self.morphology_button = QToolButton()
        self.morphology_button.setDefaultAction(self.morphology_action)
        self.morphology_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.toolbar.addWidget(self.morphology_button)
        self.interpolation_action = self.interpolation_dock.toggleViewAction()
        self.interpolation_action.setIcon(tool_icon("interpolate", "#3f6f9e"))
        self.interpolation_button = QToolButton()
        self.interpolation_button.setDefaultAction(self.interpolation_action)
        self.interpolation_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.toolbar.addWidget(self.interpolation_button)
        self.display_action = self.display_dock.toggleViewAction()
        self.display_action.setIcon(tool_icon("window", "#53666a"))
        self.display_button = QToolButton()
        self.display_button.setDefaultAction(self.display_action)
        self.display_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.toolbar.addWidget(self.display_button)
        self.streamline_action = self.streamline_dock.toggleViewAction()
        self.streamline_action.setIcon(tool_icon("streamlines", "#287f9c"))
        self.streamline_button = QToolButton()
        self.streamline_button.setDefaultAction(self.streamline_action)
        self.streamline_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toolbar.addWidget(self.streamline_button)
        self.toolbar.addSeparator()
        self.diameter_label = QLabel()
        self.toolbar.addWidget(self.diameter_label)
        self.brush_diameter = QDoubleSpinBox()
        self.brush_diameter.setRange(1.0, 80.0)
        self.brush_diameter.setValue(6.0)
        self.brush_diameter.setSuffix(" mm")
        self.brush_diameter.setSingleStep(1.0)
        self.brush_diameter.valueChanged.connect(self._brush_settings_changed)
        self.toolbar.addWidget(self.brush_diameter)
        self.shape_label = QLabel()
        self.toolbar.addWidget(self.shape_label)
        self.brush_shape = QComboBox()
        self.brush_shape.addItem("", "round")
        self.brush_shape.addItem("", "square")
        self.brush_shape.currentIndexChanged.connect(self._brush_settings_changed)
        self.toolbar.addWidget(self.brush_shape)
        self.file_menu = self.menuBar().addMenu("")
        self.file_menu.addActions(
            [
                self.import_action,
                self.new_mask_action,
                self.save_action,
                self.save_as_action,
            ]
        )
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.close_all_action)
        self.edit_menu = self.menuBar().addMenu("")
        self.edit_menu.addActions(
            [
                self.undo_action,
                self.redo_action,
                self.copy_frame_action,
                self.paste_frame_action,
                self.frame_scope_menu.menuAction(),
                self.copy_previous_frame_action,
                self.copy_next_frame_action,
                *self.tool_actions.values(),
            ]
        )
        self.view_menu = self.menuBar().addMenu("")
        self.image_previews_action = QAction("", self, checkable=True)
        self.image_previews_action.setChecked(True)
        self.image_previews_action.toggled.connect(self._toggle_image_previews)
        self.view_menu.addAction(self.image_previews_action)
        self.view_menu.addAction(self.threshold_mask_action)
        self.view_menu.addSeparator()
        self.view_menu.addAction(self.threshold_dock.toggleViewAction())
        self.view_menu.addAction(self.grow_dock.toggleViewAction())
        self.view_menu.addAction(self.morphology_action)
        self.view_menu.addAction(self.interpolation_action)
        self.view_menu.addAction(self.display_action)
        self.view_menu.addAction(self.streamline_action)
        self.settings_action = QAction("", self)
        self.settings_action.triggered.connect(self._open_settings)
        self.edit_menu.addSeparator()
        self.edit_menu.addAction(self.settings_action)

        decrease = QAction(self)
        decrease.setShortcut(QKeySequence("["))
        decrease.triggered.connect(lambda: self.brush_diameter.stepDown())
        self.addAction(decrease)
        increase = QAction(self)
        increase.setShortcut(QKeySequence("]"))
        increase.triggered.connect(lambda: self.brush_diameter.stepUp())
        self.addAction(increase)
        self.cancel_contour_action = QAction(self)
        self.cancel_contour_action.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        self.cancel_contour_action.triggered.connect(self._cancel_active_selection)
        self.addAction(self.cancel_contour_action)
        self._brush_settings_changed()

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #e8eeee;
                color: #172326;
                font-family: "Noto Sans", "Segoe UI";
                font-size: 10pt;
            }
            QMenuBar, QMenu, QToolBar, QStatusBar { background: #f8fafa; }
            QMenuBar { border-bottom: 1px solid #c7d0d2; }
            QMenuBar::item:selected, QMenu::item:selected { background: #d7eaec; }
            QToolBar { border-bottom: 1px solid #b8c5c8; spacing: 4px; padding: 6px; }
            QToolBar::separator { background: #cbd4d6; width: 1px; margin: 4px 6px; }
            QToolButton { padding: 5px 7px; border: 1px solid transparent; border-radius: 3px; }
            QToolButton:hover { background: #e2ecee; border-color: #aec3c7; }
            QToolButton:pressed { background: #cfdee0; }
            QToolButton:checked { background: #c3e4e6; border-color: #16808a; color: #083f45; }
            QToolButton:disabled { color: #98a4a6; }
            QComboBox, QDoubleSpinBox, QSpinBox {
                background: #ffffff; border: 1px solid #a9b9bc; border-radius: 3px;
                min-height: 22px; padding: 3px 7px;
            }
            QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus {
                border-color: #168894;
            }
            QSlider::groove:horizontal { height: 6px; background: #b8c4c6; border-radius: 3px; }
            QSlider::sub-page:horizontal { background: #168894; border-radius: 3px; }
            QSlider::handle:horizontal {
                width: 17px; margin: -6px 0; background: #ffffff;
                border: 2px solid #087d89; border-radius: 8px;
            }
            QCheckBox { spacing: 7px; font-weight: 600; }
            QCheckBox::indicator { width: 17px; height: 17px; }
            QLabel#sectionTitle {
                background: #17282c; color: #e8f0f1; padding: 7px 10px; font-weight: 700;
            }
            QWidget#viewerHeader { background: #17282c; }
            QWidget#viewerHeader QLabel, QWidget#viewerHeader QCheckBox {
                background: transparent; color: #e8f0f1; font-weight: 700;
            }
            QWidget#labelPanel { background: #f5f8f8; border: 1px solid #bdc9cb; }
            QListWidget { background: #ffffff; border: 1px solid #c1cdcf; outline: 0; }
            QListWidget::item { min-height: 29px; padding: 3px 5px; }
            QListWidget::item:hover { background: #eef5f5; }
            QListWidget::item:selected { background: #c9e5e7; color: #10282c; }
            QWidget#temporalPanel { background: #d7e0e1; }
            QSplitter::handle { background: #9eafb2; width: 3px; }
            QStatusBar { border-top: 1px solid #c6d0d2; }
            """
        )

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if hasattr(self, "toolbar"):
            style = (
                Qt.ToolButtonStyle.ToolButtonIconOnly
                if event.size().width() < 1750
                else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            )
            self.toolbar.setToolButtonStyle(style)

    def _set_language(self, language: str) -> None:
        self.language = "en"
        self.settings.setValue("language", self.language)
        self._retranslate_ui()

    def _retranslate_ui(self) -> None:
        self.setWindowTitle(self._tr("window_title"))
        self.image_source_label.setText(self._tr("display_image"))
        self.mask_source_label.setText(self._tr("edit_mask"))
        self.temporal_header_label.setText(self._tr("temporal_view"))
        self._update_temporal_stretch_tooltip()
        self.render_title.setText(self._tr("render_3d"))
        self.render_toggle.setText(self._tr("render_enabled"))
        self.render_toggle.setToolTip(self._tr("render_enabled_tip"))
        self.render_opacity_label.setText(
            self._tr("render_opacity", value=round(self._render_3d_opacity * 100.0))
        )
        self.render_opacity.setToolTip(self._tr("render_opacity_tip"))
        self.viewer_3d.setToolTip(self._tr("viewer_3d_tip"))
        self.slider_axis_label.setText(self._tr("slider_axis"))
        self.slider_axis.setItemText(0, f"T {self._tr('time')}")
        self.toolbar.setWindowTitle(self._tr("toolbar"))
        self.import_action.setText(self._tr("import"))
        self.import_action.setToolTip(self._tr("import_tip"))
        self.new_mask_action.setText(self._tr("new_mask"))
        self.save_action.setText(self._tr("save"))
        self.save_as_action.setText(self._tr("save_as"))
        self.close_all_action.setText(self._tr("close_all"))
        self.undo_action.setText(self._tr("undo"))
        self.redo_action.setText(self._tr("redo"))
        self.copy_frame_action.setText(self._tr("copy_frame"))
        copy_shortcut = self.shortcuts.get("copy_frame", "")
        self.copy_frame_action.setToolTip(
            f"{self._tr('copy_frame_tip')} ({copy_shortcut})"
            if copy_shortcut
            else self._tr("copy_frame_tip")
        )
        self.paste_frame_action.setText(self._tr("paste_frame"))
        paste_shortcut = self.shortcuts.get("paste_frame", "")
        self.paste_frame_action.setToolTip(
            f"{self._tr('paste_frame_tip')} ({paste_shortcut})"
            if paste_shortcut
            else self._tr("paste_frame_tip")
        )
        self.frame_scope_menu.setTitle(self._tr("frame_scope_menu"))
        self.frame_scope_actions["all"].setText(self._tr("frame_scope_all"))
        self.frame_scope_actions["active"].setText(self._tr("frame_scope_active"))
        self.frame_scope_actions[self._copied_frame_scope].setChecked(True)
        scope_text = self._frame_copy_scope_text()
        self.frame_scope_button.setToolTip(
            self._tr("frame_scope_tip", scope=scope_text)
        )
        self.copy_previous_frame_action.setText(self._tr("copy_previous_frame"))
        previous_shortcut = self.shortcuts.get("copy_previous_frame", "")
        self.copy_previous_frame_action.setToolTip(
            f"{self._tr('copy_previous_frame_tip')} ({previous_shortcut})"
            if previous_shortcut
            else self._tr("copy_previous_frame_tip")
        )
        self.copy_next_frame_action.setText(self._tr("copy_next_frame"))
        next_shortcut = self.shortcuts.get("copy_next_frame", "")
        self.copy_next_frame_action.setToolTip(
            f"{self._tr('copy_next_frame_tip')} ({next_shortcut})"
            if next_shortcut
            else self._tr("copy_next_frame_tip")
        )
        for name, action in self.tool_actions.items():
            action.setText(self._tr(name))
        self.diameter_label.setText(self._tr("diameter"))
        self.brush_diameter.setToolTip(self._tr("brush_size_tip"))
        self.shape_label.setText(self._tr("shape"))
        self.brush_shape.setItemText(0, self._tr("round_shape"))
        self.brush_shape.setItemText(1, self._tr("square_shape"))
        self.all_frames_toggle.setText(self._tr("all_frames"))
        self.all_frames_toggle.setToolTip(self._tr("all_frames_tip"))
        self.threshold_bypass_toggle.setText(self._tr("threshold_bypass"))
        self.threshold_bypass_toggle.setToolTip(self._tr("threshold_bypass_tip"))
        self.all_frames_bypass_toggle.setText(self._tr("all_frames_bypass"))
        self.all_frames_bypass_toggle.setToolTip(self._tr("all_frames_bypass_tip"))
        self.all_frames_current_threshold_toggle.setText(
            self._tr("all_frames_current_threshold")
        )
        self.all_frames_current_threshold_toggle.setToolTip(
            self._tr("all_frames_current_threshold_tip")
        )
        self.threshold_mask_action.setText(self._tr("threshold_mask"))
        self.settings_action.setText(self._tr("settings"))
        self.image_previews_action.setText(self._tr("image_previews"))
        self.threshold_dock.setWindowTitle(self._tr("threshold_dock"))
        self.grow_dock.setWindowTitle(self._tr("grow_dock"))
        self.lasso_dock.setWindowTitle(self._tr("lasso_dock"))
        self.morphology_dock.setWindowTitle(self._tr("morphology_dock"))
        self.morphology_action.setText(self._tr("morphology"))
        self.interpolation_dock.setWindowTitle(self._tr("interpolation_dock"))
        self.interpolation_action.setText(self._tr("interpolation"))
        self.display_dock.setWindowTitle(self._tr("display_dock"))
        self.display_action.setText(self._tr("display_dock"))
        self.streamline_dock.setWindowTitle(self._tr("stream_dock"))
        self.streamline_action.setText(self._tr("stream_dock"))
        self.streamline_panel.set_language(self.language)
        self.file_menu.setTitle(self._tr("file"))
        self.edit_menu.setTitle(self._tr("edit"))
        self.view_menu.setTitle(self._tr("view"))
        self.label_panel.set_language(self.language)
        self.threshold_panel.set_language(self.language)
        self.grow_panel.set_language(self.language)
        self.lasso_panel.set_language(self.language)
        self.morphology_panel.set_language(self.language)
        self.interpolation_panel.set_language(self.language)
        self.window_level_panel.set_language(self.language)
        self.image_previews.set_language(self.language)
        self._sync_frame_label_timeline()
        self._refresh_cursor_status()
        if self.active_image is None:
            self.statusBar().showMessage(self._tr("load_start"))

    def _apply_orientation_settings(
        self, settings: OrientationSettings, *, render: bool = True
    ) -> None:
        for view in self.slice_views.values():
            view.set_orientation_settings(settings)
        self.temporal_view.set_orientation_settings(settings)
        self.image_previews.set_orientation_settings(settings)
        self.viewer_3d.set_orientation_settings(settings, render=render)

    def _open_settings(self) -> None:
        original_camera = self.viewer_3d.capture_camera()
        dialog = SettingsDialog(
            self.language,
            self.shortcuts,
            self,
            render_settings=self.render_settings,
            orientation_settings=self.orientation_settings,
        )
        dialog.renderSettingsChanged.connect(self.viewer_3d.set_render_settings)
        dialog.orientationSettingsChanged.connect(self._apply_orientation_settings)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            self.viewer_3d.set_render_settings(self.render_settings)
            self._apply_orientation_settings(self.orientation_settings, render=False)
            self.viewer_3d.restore_camera(original_camera)
            return
        language, shortcuts = dialog.values()
        self.render_settings = dialog.render_values()
        self.orientation_settings = dialog.orientation_values()
        self.shortcuts = shortcuts
        for key, value in shortcuts.items():
            self.settings.setValue(f"shortcuts/{key}", value)
        self._apply_shortcuts()
        self._set_language(language)
        for key, value in self.render_settings.as_dict().items():
            self.settings.setValue(f"render3d/{key}", value)
        self.viewer_3d.set_render_settings(self.render_settings)
        for key, value in self.orientation_settings.as_dict().items():
            self.settings.setValue(f"view_orientation/{key}", value)
        self._apply_orientation_settings(self.orientation_settings)

    def _apply_shortcuts(self) -> None:
        if not hasattr(self, "tool_actions"):
            return
        for key in (
            "brush",
            "eraser",
            "lasso",
            "contour",
            "grow",
        ):
            self.tool_actions[key].setShortcut(QKeySequence(self.shortcuts.get(key, "")))
        self.tool_actions["picker"].setShortcut(QKeySequence())
        self.copy_frame_action.setShortcut(
            QKeySequence(self.shortcuts.get("copy_frame", ""))
        )
        self.paste_frame_action.setShortcut(
            QKeySequence(self.shortcuts.get("paste_frame", ""))
        )
        self.copy_previous_frame_action.setShortcut(
            QKeySequence(self.shortcuts.get("copy_previous_frame", ""))
        )
        self.copy_next_frame_action.setShortcut(
            QKeySequence(self.shortcuts.get("copy_next_frame", ""))
        )
        self._update_temporal_stretch_tooltip()

    @staticmethod
    def _normalize_temporal_time_stretch(value: object) -> float:
        try:
            requested = float(value)
        except (TypeError, ValueError):
            return TEMPORAL_TIME_STRETCHES[0]
        return min(TEMPORAL_TIME_STRETCHES, key=lambda option: abs(option - requested))

    def _update_temporal_stretch_tooltip(self) -> None:
        if not hasattr(self, "temporal_stretch_button"):
            return
        shortcut = self.shortcuts.get("temporal_stretch", "")
        self.temporal_stretch_button.setToolTip(
            self._tr(
                "temporal_stretch_tip",
                value=int(self._temporal_time_stretch),
                shortcut=shortcut,
            )
        )

    def _set_temporal_time_stretch(self, value: float) -> None:
        stretch = self._normalize_temporal_time_stretch(value)
        if stretch == self._temporal_time_stretch:
            return
        self._temporal_time_stretch = stretch
        self.settings.setValue("temporal/time_stretch", stretch)
        self.temporal_view.set_time_stretch(stretch)
        self._update_temporal_stretch_tooltip()
        self.refresh_views()
        self.statusBar().showMessage(
            self._tr("temporal_stretch_changed", value=int(stretch)), 2500
        )

    def _cycle_temporal_time_stretch(self) -> None:
        current = TEMPORAL_TIME_STRETCHES.index(self._temporal_time_stretch)
        self._set_temporal_time_stretch(
            TEMPORAL_TIME_STRETCHES[(current + 1) % len(TEMPORAL_TIME_STRETCHES)]
        )

    def _event_matches(self, event: QKeyEvent, shortcut_key: str) -> bool:
        sequence = QKeySequence(self.shortcuts.get(shortcut_key, ""))
        return sequence.count() == 1 and event.keyCombination() == sequence[0]

    def eventFilter(self, watched: object, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if event.type() in {
            QEvent.Type.ApplicationDeactivate,
            QEvent.Type.WindowDeactivate,
        }:
            self._clear_edit_mode_holds()
            self._set_labels_hidden_held(False)
            self._set_picker_held(False)
            return super().eventFilter(watched, event)
        if event.type() not in {QEvent.Type.KeyPress, QEvent.Type.KeyRelease}:
            return super().eventFilter(watched, event)
        if not self.isActiveWindow():
            return super().eventFilter(watched, event)
        key_event = event
        if not isinstance(key_event, QKeyEvent):
            return super().eventFilter(watched, event)
        editing_text = isinstance(watched, (QLineEdit, QAbstractSpinBox, QComboBox))
        pressed = event.type() == QEvent.Type.KeyPress
        # Navigation remains active during key auto-repeat, allowing held
        # Left/Right keys to wrap through time and held Up/Down keys to wrap
        # through the preferred spatial slice. Other held shortcuts stay
        # one-shot interactions.
        if key_event.isAutoRepeat() and not (
            pressed
            and not editing_text
            and (
                self._event_matches(key_event, "previous_time")
                or self._event_matches(key_event, "next_time")
                or (
                    key_event.modifiers() == Qt.KeyboardModifier.NoModifier
                    and key_event.key() in {Qt.Key.Key_Up, Qt.Key.Key_Down}
                )
            )
        ):
            return super().eventFilter(watched, event)
        for shortcut_key in (
            "all_frames_hold",
            "threshold_bypass",
            "all_frames_bypass",
            "all_frames_current_threshold",
        ):
            if (
                self.active_mask is not None
                and self._event_matches(key_event, shortcut_key)
                and (
                    (pressed and not editing_text)
                    or self._edit_mode_shortcut_is_held(shortcut_key)
                )
            ):
                self._handle_edit_mode_shortcut(shortcut_key, pressed)
                return True
        if pressed and self._event_matches(key_event, "picker") and not editing_text:
            self._set_picker_held(pressed)
            return True
        picker_sequence = QKeySequence(self.shortcuts.get("picker", ""))
        if (
            not pressed
            and self._picker_held
            and picker_sequence.count() == 1
            and key_event.key() == picker_sequence[0].key()
        ):
            self._set_picker_held(False)
            return True
        if self._event_matches(key_event, "hide_labels_hold") and (
            (pressed and not editing_text) or self._labels_hidden_held
        ):
            self._set_labels_hidden_held(pressed)
            return True
        if pressed and not editing_text:
            if self._event_matches(key_event, "frame_label"):
                self._add_frame_label()
                return True
            if self._event_matches(key_event, "copy_frame"):
                self._copy_current_frame()
                return True
            if self._event_matches(key_event, "paste_frame"):
                self._paste_copied_frame()
                return True
            if self._event_matches(key_event, "copy_previous_frame"):
                self._copy_adjacent_frame(-1)
                return True
            if self._event_matches(key_event, "copy_next_frame"):
                self._copy_adjacent_frame(1)
                return True
            if key_event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter}:
                if self._pending_contour is not None:
                    self._confirm_contour(self._pending_contour.plane)
                    return True
            if key_event.modifiers() == Qt.KeyboardModifier.NoModifier:
                if key_event.key() == Qt.Key.Key_Up:
                    self._step_preferred_slice(1)
                    return True
                if key_event.key() == Qt.Key.Key_Down:
                    self._step_preferred_slice(-1)
                    return True
            if self._event_matches(key_event, "previous_time"):
                self._step_time(-1)
                return True
            if self._event_matches(key_event, "next_time"):
                self._step_time(1)
                return True
            if self._event_matches(key_event, "reset_view"):
                if self.image_previews.reset_hovered_preview(watched):
                    return True
                self._reset_2d_views()
                return True
            if self._event_matches(key_event, "temporal_stretch"):
                self._cycle_temporal_time_stretch()
                return True
        return super().eventFilter(watched, event)

    def _frame_copy_scope_text(self) -> str:
        return self._tr(
            "frame_scope_all"
            if self._copied_frame_scope == "all"
            else "frame_scope_active"
        )

    def _set_frame_copy_scope(self, scope: str) -> None:
        if scope not in {"all", "active"}:
            return
        self._copied_frame_scope = scope
        self.settings.setValue("frame_copy/scope", scope)
        if hasattr(self, "frame_scope_actions"):
            self.frame_scope_actions[scope].setChecked(True)
            self.frame_scope_button.setToolTip(
                self._tr("frame_scope_tip", scope=self._frame_copy_scope_text())
            )
        self.statusBar().showMessage(
            self._tr("frame_scope_changed", scope=self._frame_copy_scope_text()),
            2500,
        )

    def _copy_current_frame(self) -> None:
        """Keep a private frame snapshot for a later paste."""
        mask = self.active_mask
        if mask is None:
            return
        frame = int(np.clip(self.cursor[3], 0, mask.frame_count - 1))
        self._copied_frame = mask.data[..., frame].copy()
        self._copied_frame_mask = mask
        self._copied_frame_index = frame
        self._copied_frame_label_value = (
            int(self.active_label_value) if self._copied_frame_scope == "active" else None
        )
        self._update_enabled_state()
        if self._copied_frame_scope == "active" and self._copied_frame_label_value is not None:
            message = self._tr(
                "frame_copied_active",
                frame=frame + 1,
                label=self._copied_frame_label_value,
            )
        else:
            message = self._tr("frame_copied", frame=frame + 1)
        self.statusBar().showMessage(message, 3000)

    def _paste_copied_frame(self) -> None:
        """Replace the active frame with the copied snapshot as one undoable edit."""
        mask = self.active_mask
        copied = self._copied_frame
        source_mask = self._copied_frame_mask
        source_frame = self._copied_frame_index
        if (
            mask is None
            or copied is None
            or source_mask is not mask
            or source_frame is None
            or copied.shape != mask.shape_xyz
        ):
            self.statusBar().showMessage(self._tr("frame_paste_unavailable"), 3500)
            return
        self._cancel_pending_contour(silent=True)
        self._clear_lasso_overlays()
        target_frame = int(np.clip(self.cursor[3], 0, mask.frame_count - 1))
        self._paste_frame_snapshot(
            mask,
            source_frame,
            target_frame,
            copied,
            self._copied_frame_scope,
            self._copied_frame_label_value,
        )

    def _copy_adjacent_frame(self, delta: int) -> None:
        """Copy a neighboring frame into the current frame without changing the buffer."""
        mask = self.active_mask
        if mask is None:
            return
        target_frame = int(np.clip(self.cursor[3], 0, mask.frame_count - 1))
        source_frame = target_frame + int(delta)
        if not 0 <= source_frame < mask.frame_count:
            self.statusBar().showMessage(self._tr("frame_adjacent_unavailable"), 3000)
            return
        self._cancel_pending_contour(silent=True)
        self._clear_lasso_overlays()
        snapshot = mask.data[..., source_frame].copy()
        label_value = (
            int(self.active_label_value) if self._copied_frame_scope == "active" else None
        )
        self._paste_frame_snapshot(
            mask,
            source_frame,
            target_frame,
            snapshot,
            self._copied_frame_scope,
            label_value,
        )

    def _paste_frame_snapshot(
        self,
        mask: Sequence4D,
        source_frame: int,
        target_frame: int,
        snapshot: np.ndarray,
        scope: str,
        label_value: int | None,
    ) -> None:
        before = mask.data[..., target_frame : target_frame + 1].copy()
        if scope == "active":
            if label_value is None or int(label_value) <= 0:
                self.statusBar().showMessage(self._tr("frame_paste_unavailable"), 3500)
                return
            label = int(label_value)
            after = before[..., 0].copy()
            after[after == label] = 0
            source_label = snapshot == label
            after[source_label & (after == 0)] = label
        else:
            after = np.asarray(snapshot).copy()
        if np.array_equal(before[..., 0], after):
            self.statusBar().showMessage(
                self._tr("frame_paste_no_changes", frame=target_frame + 1), 3000
            )
            return
        mask.data[..., target_frame] = after
        command = build_edit_command(mask, (target_frame,), before, target_frame)
        if command is None:
            return
        mask.dirty = True
        self._undo_stack.append(command)
        self._undo_stack = self._undo_stack[-30:]
        self._redo_stack.clear()
        self._update_mask_combo_text()
        self._sync_label_panel()
        self.refresh_views()
        self._refresh_3d(dirty_values=command.changed_label_values())
        self._update_enabled_state()
        self.statusBar().showMessage(
            self._tr(
                "frame_pasted",
                source=source_frame + 1,
                target=target_frame + 1,
                count=command.flat_indices.size,
            ),
            4500,
        )

    def _step_time(self, delta: int) -> None:
        image = self.active_image
        if image is None:
            return
        previous = self.cursor[3]
        frame_count = int(image.frame_count)
        if frame_count <= 0:
            return
        self.cursor[3] = int((previous + int(delta)) % frame_count)
        if self.cursor[3] == previous:
            return
        self._clear_lasso_overlays()
        self.refresh_views()
        self._refresh_navigation_3d()

    def _sync_window_controls(self) -> None:
        low, high = self._levels
        width = max(float(high - low), 1e-9)
        center = float((low + high) * 0.5)
        self.window_level_panel.set_values(center, width)

    def _window_level_changed(self, center: float, width: float) -> None:
        width = max(float(width), 1e-9)
        self._levels = (center - width * 0.5, center + width * 0.5)
        image = self.active_image
        if image is not None:
            self._image_levels[id(image)] = self._levels
        for view in [*self.slice_views.values(), self.temporal_view]:
            view.set_levels(self._levels)

    def _adjust_window_level(self, delta_width: float, delta_level: float) -> None:
        data_low, data_high = self._image_value_range
        span = max(float(data_high - data_low), 1e-9)
        low, high = self._levels
        center = (low + high) * 0.5 - float(delta_level) * span / 200.0
        width = high - low + float(delta_width) * span / 200.0
        center = float(np.clip(center, data_low, data_high))
        width = float(np.clip(width, max(span / 1000.0, 1e-9), span * 2.0))
        self.window_level_panel.set_values(center, width)
        self._window_level_changed(center, width)

    def _invalidate_threshold(self) -> None:
        self._threshold_cache = None
        self._threshold_signature = None
        self._threshold_frame_cache.clear()
        self._threshold_frame_signature = None

    def _threshold_changed(self) -> None:
        self._cancel_pending_contour(silent=True)
        self._invalidate_threshold()
        self.refresh_views()

    def _threshold_method_changed(self, method: str) -> None:
        image = self.active_image
        if image is None:
            return
        if method == "manual":
            self._threshold_changed()
            return
        try:
            lower, upper = automatic_thresholds(
                image.data[..., self.cursor[3]], method
            )
            if method != "hysteresis":
                upper = self._image_value_range[1]
            self.threshold_panel.set_bounds(lower, upper)
        except Exception as error:
            QMessageBox.critical(self, self._tr("threshold_failed"), str(error))

    def _threshold_parameters(
        self,
    ) -> tuple[Sequence4D, str, float, float, int, tuple[object, ...]] | None:
        image = self.active_image
        if image is None:
            return None
        lower, upper = self.threshold_panel.intensity_bounds
        method = self.threshold_panel.method_key
        radius = int(self.threshold_panel.radius.value())
        signature = (
            id(image),
            method,
            lower,
            upper,
            radius,
        )
        return image, method, lower, upper, radius, signature

    def _threshold_frame(self, frame: int) -> np.ndarray | None:
        parameters = self._threshold_parameters()
        if parameters is None:
            return None
        image, method, lower, upper, radius, signature = parameters
        if signature != self._threshold_frame_signature:
            self._threshold_frame_cache.clear()
            self._threshold_frame_signature = signature
        frame = int(np.clip(frame, 0, image.frame_count - 1))
        if frame not in self._threshold_frame_cache:
            self._threshold_frame_cache[frame] = build_threshold_mask(
                image.data[..., frame], method, lower, upper, radius
            )
        return self._threshold_frame_cache[frame]

    def _threshold_selection(self) -> np.ndarray | None:
        parameters = self._threshold_parameters()
        if parameters is None:
            return None
        image, method, lower, upper, radius, signature = parameters
        if self._threshold_cache is None or signature != self._threshold_signature:
            if method == "manual" or method in GLOBAL_METHODS:
                selection = build_threshold_mask(image.data, method, lower, upper, radius)
            else:
                selection = np.empty(image.data.shape, dtype=bool)
                for frame in range(image.frame_count):
                    selection[..., frame] = self._threshold_frame(frame)
            self._threshold_cache = selection
            self._threshold_signature = signature
            self._threshold_frame_cache = {
                frame: selection[..., frame] for frame in range(image.frame_count)
            }
            self._threshold_frame_signature = signature
        return self._threshold_cache

    def _applied_threshold_is_active(self) -> bool:
        image = self.active_image
        selection = self._applied_threshold_mask
        return bool(
            self._applied_threshold_visible
            and image is not None
            and self._applied_threshold_matches_active_image()
            and selection is not None
            and selection.shape == image.data.shape
        )

    def _applied_threshold_matches_active_image(self) -> bool:
        image = self.active_image
        source = self._applied_threshold_image
        selection = self._applied_threshold_mask
        return bool(
            image is not None
            and source is not None
            and selection is not None
            and selection.shape == image.data.shape
            and source.compatible_with(image)
        )

    def _active_threshold_frame(self, frame: int) -> np.ndarray | None:
        if not self._applied_threshold_is_active():
            return None
        selection = self._applied_threshold_mask
        assert selection is not None
        frame = int(np.clip(frame, 0, selection.shape[3] - 1))
        return selection[..., frame]

    def _active_threshold_selection(self) -> np.ndarray | None:
        return self._applied_threshold_mask if self._applied_threshold_is_active() else None

    def _apply_threshold_mask(self) -> None:
        image, mask = self.active_image, self.active_mask
        if image is None or mask is None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            selection = self._threshold_selection()
            if selection is None:
                return
            self._applied_threshold_mask = np.asarray(selection, dtype=bool).copy()
            self._applied_threshold_image = image
            self._applied_threshold_visible = True
        except Exception as error:
            QMessageBox.critical(self, self._tr("threshold_failed"), str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._sync_label_panel()
        self.refresh_views()
        self.statusBar().showMessage(self._tr("threshold_applied"), 4000)

    def _create_label_from_threshold(self) -> None:
        mask = self.active_mask
        selection = self._applied_threshold_mask
        if mask is None or selection is None or not self._applied_threshold_matches_active_image():
            return
        definitions = self._labels_for(mask)
        value = 1
        maximum = int(np.iinfo(mask.data.dtype).max)
        while value in definitions and value <= maximum:
            value += 1
        if value > maximum:
            self.statusBar().showMessage(self._tr("threshold_label_full"), 5000)
            return

        # Copy the applied snapshot into background only, across every frame.
        # Display visibility and the current drawing scope do not alter conversion.
        indices = np.flatnonzero(selection & (mask.data == 0)).astype(np.intp, copy=False)
        if not indices.size:
            self.statusBar().showMessage(self._tr("threshold_label_empty"), 5000)
            return
        command = EditCommand(
            mask,
            indices,
            np.zeros(indices.size, dtype=mask.data.dtype),
            np.full(indices.size, value, dtype=mask.data.dtype),
            self.cursor[3],
        )
        self._cancel_pending_contour(silent=True)
        self._clear_lasso_overlays()
        definitions[value] = default_label(value)
        definitions[value].name = self._tr("label_default", value=value)
        command.redo()
        self._undo_stack.append(command)
        self._undo_stack = self._undo_stack[-30:]
        self._redo_stack.clear()
        self.active_label_value = value
        self._sync_label_panel()
        self._update_mask_combo_text()
        self.refresh_views()
        self._refresh_3d(dirty_values={value})
        self._update_enabled_state()
        self.statusBar().showMessage(
            self._tr("threshold_label_created", value=value, count=indices.size), 5000
        )

    def _threshold_visibility_changed(self, visible: bool) -> None:
        self._applied_threshold_visible = bool(visible)
        self.refresh_views()

    def _threshold_opacity_changed(self, opacity: float) -> None:
        self._applied_threshold_opacity = float(np.clip(opacity, 0.0, 1.0))
        self._refresh_label_overlays()

    def _delete_threshold_mask(self) -> None:
        if self._applied_threshold_mask is None:
            return
        self._applied_threshold_mask = None
        self._applied_threshold_image = None
        self._applied_threshold_visible = True
        self._sync_label_panel()
        self.refresh_views()
        self.statusBar().showMessage(self._tr("threshold_deleted"), 3500)

    def _toggle_image_previews(self, enabled: bool) -> None:
        self.image_previews.set_collapsed(not enabled)
        self._rebuild_image_previews()

    def _image_previews_collapsed(self, collapsed: bool) -> None:
        self.image_previews_action.blockSignals(True)
        self.image_previews_action.setChecked(not collapsed)
        self.image_previews_action.blockSignals(False)
        if not collapsed:
            self._update_image_previews()

    def _preview_plane_changed(self, _plane: str) -> None:
        self._update_image_previews()

    def _preview_levels_changed(self, index: int, low: float, high: float) -> None:
        if 0 <= index < len(self.images):
            self._image_levels[id(self.images[index])] = (float(low), float(high))

    def _rebuild_image_previews(self) -> None:
        if not hasattr(self, "image_previews_action"):
            return
        if len(self.images) <= 1:
            self.image_previews.hide()
            return
        self.image_previews.rebuild(
            self.images,
            self.image_combo.currentIndex(),
            self._image_levels,
        )
        self.image_previews.set_collapsed(not self.image_previews_action.isChecked(), emit=False)
        self._update_image_previews()
        self.image_previews.set_label_overlays_visible(not self._labels_hidden_held)

    def _update_image_previews(self, labels_only: bool = False) -> None:
        method = (
            self.image_previews.update_label_overlays
            if labels_only
            else self.image_previews.update_images
        )
        method(
            self.images,
            tuple(self.cursor),
            reference_image=self.active_image,
            mask=self.active_mask,
            labels=self.active_labels,
            global_opacity=self._global_label_opacity,
        )

    def _view_double_clicked(self, plane: str) -> None:
        if self._pending_contour is not None:
            self._confirm_contour(plane)
            return
        widgets: dict[str, QWidget] = {
            **self.slice_views,
            "X-T": self.temporal_panel,
            "Y-T": self.temporal_panel,
            "Z-T": self.temporal_panel,
        }
        if self._maximized_plane == plane:
            self._maximized_plane = None
            self._restore_view_grid_layout()
            self._rebuild_image_previews()
            return
        self._maximized_plane = plane
        selected = widgets[plane]
        for widget in [*self.slice_views.values(), self.temporal_panel]:
            self.view_grid_layout.removeWidget(widget)
            widget.setVisible(widget is selected)
        self.view_grid_layout.addWidget(selected, 0, 0, 2, 2)
        selected.show()
        self.image_previews.hide()

    def _restore_view_grid_layout(self) -> None:
        placements = (
            (self.slice_views["X-Y"], 0, 0),
            (self.slice_views["X-Z"], 0, 1),
            (self.slice_views["Y-Z"], 1, 0),
            (self.temporal_panel, 1, 1),
        )
        for widget, _row, _column in placements:
            self.view_grid_layout.removeWidget(widget)
        for widget, row, column in placements:
            self.view_grid_layout.addWidget(widget, row, column)
            widget.show()

    def _reset_2d_views(self) -> None:
        if self._maximized_plane in TEMPORAL_AXES:
            self.temporal_view.reset_view()
        elif self._maximized_plane in self.slice_views:
            self.slice_views[self._maximized_plane].reset_view()
        else:
            for view in [*self.slice_views.values(), self.temporal_view]:
                view.reset_view()

    @property
    def active_image(self) -> Sequence4D | None:
        index = self.image_combo.currentIndex()
        return self.images[index] if 0 <= index < len(self.images) else None

    @property
    def selected_mask(self) -> Sequence4D | None:
        index = self.mask_combo.currentIndex()
        return self.masks[index] if 0 <= index < len(self.masks) else None

    @property
    def active_mask(self) -> Sequence4D | None:
        mask = self.selected_mask
        image = self.active_image
        return mask if mask is not None and image is not None and image.compatible_with(mask) else None

    @property
    def active_labels(self) -> dict[int, LabelDefinition]:
        mask = self.active_mask
        return self._labels_for(mask) if mask is not None else {}

    def _labels_for(self, mask: Sequence4D) -> dict[int, LabelDefinition]:
        key = id(mask)
        if key not in self._mask_labels:
            self._mask_labels[key] = labels_from_sequence(mask)
        return self._mask_labels[key]

    def _sync_label_panel(self) -> None:
        mask = self.selected_mask
        definitions = self._labels_for(mask) if mask is not None else {}
        threshold_present = bool(
            self.active_mask is not None
            and self._applied_threshold_mask is not None
            and self._applied_threshold_matches_active_image()
        )
        self.label_panel.set_labels(
            definitions,
            self.active_label_value,
            threshold_present=threshold_present,
            threshold_visible=self._applied_threshold_visible,
            threshold_opacity=self._applied_threshold_opacity,
            streamline_present=self.streamline_panel.enabled.isChecked(),
            streamline_visible=self._streamline_visible,
            streamline_opacity=self.streamline_panel.opacity.value(),
        )
        self.lasso_panel.set_labels(definitions, self.active_label_value)

    def open_import_dialog(self) -> None:
        selected, _ = QFileDialog.getOpenFileNames(
            self, self._tr("import_title"), "", MEDICAL_IMAGE_FILTER
        )
        paths = [Path(path).expanduser().resolve() for path in selected]
        if paths:
            self._import_paths(paths, prompt=True)

    def _import_paths(self, paths: list[Path], prompt: bool) -> None:
        paths = list(dict.fromkeys(paths))
        inferred = {
            path
            for path in paths
            if any(token in path.name.lower() for token in MASK_NAME_TOKENS)
        }
        if prompt or len(paths) > 1:
            dialog = ImportSelectionDialog(paths, inferred, self.language, self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            selections = dialog.selections()
        else:
            selections = [(paths[0], paths[0] in inferred)]
        for path, is_mask in selections:
            self._load_with_feedback(path, is_mask)

    def open_image_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, self._tr("load_image_title"), "", MEDICAL_IMAGE_FILTER
        )
        for path in paths:
            self._load_with_feedback(path, is_mask=False)

    def open_mask_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, self._tr("load_mask_title"), "", MEDICAL_IMAGE_FILTER
        )
        for path in paths:
            self._load_with_feedback(path, is_mask=True)

    def _load_with_feedback(self, path: str | Path, is_mask: bool) -> None:
        try:
            self.load_mask(path) if is_mask else self.load_image(path)
        except Exception as error:
            QMessageBox.critical(self, self._tr("load_failed"), f"{path}\n\n{error}")

    def load_image(self, path: str | Path) -> Sequence4D:
        sequence = Sequence4D.load(path)
        self.images.append(sequence)
        self.image_combo.addItem(sequence.display_name)
        self.image_combo.setCurrentIndex(len(self.images) - 1)
        self.streamline_panel.set_sources(self.images)
        self.statusBar().showMessage(
            self._tr(
                "loaded_image",
                name=sequence.display_name,
                shape=sequence.data.shape,
                spacing=sequence.spacing_xyz,
            )
        )
        return sequence

    def load_mask(
        self,
        path: str | Path,
        frame_mapping: str | int | None = "prompt",
    ) -> Sequence4D | None:
        sequence = Sequence4D.load(path)
        image = self.active_image
        if not np.issubdtype(sequence.data.dtype, np.integer):
            raise ValueError(self._tr("mask_integer", dtype=sequence.data.dtype))
        if (
            image is not None
            and image.frame_count > 1
            and sequence.frame_count == 1
            and sequence.transform.original_ndim == 3
            and image.spatially_compatible_with(sequence)
        ):
            mapping = frame_mapping
            if mapping == "prompt":
                dialog = FrameMappingDialog(image.frame_count, self.language, self)
                if dialog.exec() != QDialog.DialogCode.Accepted:
                    return None
                mapping = dialog.target_frame()
            if mapping is not None and not isinstance(mapping, int):
                raise ValueError(f"Unknown frame mapping: {mapping}")
            sequence = sequence.map_single_frame_to(image.frame_count, mapping)
        self.masks.append(sequence)
        self._mask_labels[id(sequence)] = labels_from_sequence(sequence)
        self.mask_combo.addItem(sequence.display_name)
        self.mask_combo.setCurrentIndex(len(self.masks) - 1)
        if image is not None and not image.compatible_with(sequence):
            self.statusBar().showMessage(self._tr("mask_mismatch", name=sequence.display_name))
        else:
            self.statusBar().showMessage(self._tr("loaded_mask", name=sequence.display_name))
        return sequence

    def new_mask(self) -> None:
        image = self.active_image
        if image is None:
            QMessageBox.information(
                self, self._tr("new_mask_title"), self._tr("no_image_new_mask")
            )
            return
        mask = Sequence4D.blank_mask_from(image)
        self.masks.append(mask)
        self._mask_labels[id(mask)] = {1: default_label(1)}
        self.mask_combo.addItem(mask.display_name)
        self.mask_combo.setCurrentIndex(len(self.masks) - 1)
        self._update_mask_combo_text()

    def save_mask(self, save_as: bool = False) -> bool:
        mask = self.active_mask
        return self._save_specific_mask(mask, save_as) if mask is not None else False

    def _save_specific_mask(self, mask: Sequence4D, save_as: bool = False) -> bool:
        destination = mask.path
        if save_as or destination is None:
            default_name = "seg.nii.gz" if mask.source_format == "nifti" else "seg.seq.nrrd"
            initial = str(destination or Path.cwd() / default_name)
            selected, _ = QFileDialog.getSaveFileName(
                self,
                self._tr("save_mask_title"),
                initial,
                (
                    "NIfTI image (*.nii.gz *.nii)"
                    if mask.source_format == "nifti"
                    else "NRRD sequence (*.seq.nrrd *.nrrd *.nhdr)"
                ),
            )
            if not selected:
                return False
            destination = Path(selected)
        try:
            store_labels(mask, self._labels_for(mask))
            mask.save(destination)
        except Exception as error:
            QMessageBox.critical(self, self._tr("save_failed"), str(error))
            return False
        self._update_mask_combo_text()
        self.statusBar().showMessage(self._tr("saved", path=destination), 5000)
        return True

    def _confirm_unsaved_masks(self) -> bool:
        dirty = [mask for mask in self.masks if mask.dirty]
        if not dirty:
            return True
        choice = QMessageBox.warning(
            self,
            self._tr("unsaved_title"),
            self._tr("unsaved_message", count=len(dirty)),
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if choice == QMessageBox.StandardButton.Cancel:
            return False
        if choice == QMessageBox.StandardButton.Save:
            return all(self._save_specific_mask(mask) for mask in dirty)
        return True

    def close_all_files(self) -> bool:
        if not self.images and not self.masks:
            return True
        if not self._confirm_unsaved_masks():
            return False

        self._cancel_pending_contour(silent=True)
        self._clear_stroke()
        self._clear_lasso_3d_state()
        self._clear_lasso_overlays()
        if self._maximized_plane is not None:
            self._restore_view_grid_layout()

        self.image_combo.blockSignals(True)
        self.mask_combo.blockSignals(True)
        self.image_combo.clear()
        self.mask_combo.clear()
        self.image_combo.blockSignals(False)
        self.mask_combo.blockSignals(False)
        self._streamline_timer.stop()
        self.streamline_panel.enabled.setChecked(False)
        self.streamlines.clear()
        self._streamline_dirty = True
        self.images.clear()
        self.streamline_panel.set_sources([])
        self.viewer_3d.set_streamlines(None)
        self.masks.clear()
        self.streamline_panel.set_masks([])
        self._cursor_initialized = False
        self._last_active_image = None
        self._mask_labels.clear()
        self._image_levels.clear()
        self._image_ranges.clear()
        self._grow_footprint_offset_cache.clear()

        self.cursor = [0, 0, 0, 0]
        self.active_label_value = 1
        self._levels = (0.0, 1.0)
        self._image_value_range = (0.0, 1.0)
        self._applied_threshold_mask = None
        self._applied_threshold_image = None
        self._applied_threshold_visible = True
        self._applied_threshold_opacity = 1.0
        self._invalidate_threshold()
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._cardiac_phases.clear()
        self._frame_labels.clear()
        self._global_frame_labels.clear()
        self._copied_frame = None
        self._copied_frame_mask = None
        self._copied_frame_index = None
        self._copied_frame_label_value = None
        self._last_clicked_slice_plane = None
        self._maximized_plane = None
        self._clear_edit_mode_holds()
        self._set_labels_hidden_held(False)
        self._set_picker_held(False)
        self._hover_status_context = None
        self.cursor_status.clear()
        self._clear_edit_modes()
        self.tool_actions["brush"].setChecked(True)
        self._set_tool("brush")

        for view in self.slice_views.values():
            view.clear_view()
        self.temporal_view.clear_view()
        self.viewer_3d.set_mask(None)
        self.viewer_3d.set_cursor(None)
        self.image_previews.rebuild([], -1)
        self.image_previews.set_plane("X-Y", emit=False)
        self.temporal_mode.setCurrentIndex(0)
        self.slider_axis.setCurrentIndex(0)
        self._slider_axis_changed()
        self._sync_label_panel()
        self._sync_interpolation_panel()
        self._update_enabled_state()
        self.statusBar().showMessage(self._tr("load_start"))
        return True

    def _active_image_changed(self, _index: int) -> None:
        self._clear_stroke()
        self._cancel_pending_contour(silent=True)
        self._clear_lasso_overlays()
        self._hover_status_context = None
        self.cursor_status.clear()
        image = self.active_image
        if image is None:
            self.refresh_views()
            return
        self._ensure_cardiac_phases(image)
        if not self._cursor_initialized:
            # Pick a useful initial time once; image switching preserves location.
            initial_time = (
                phases.peak
                if (phases := self._cardiac_phases.get(id(image))) is not None
                else strongest_signal_frame(image.data)
            )
            self.cursor = [
                *(max(0, size // 2) for size in image.data.shape[:3]),
                initial_time,
            ]
            self._cursor_initialized = True
        else:
            previous_image = self._last_active_image
            if previous_image is not None:
                previous_xyz = np.asarray(self.cursor[:3], dtype=float)
                previous_world = np.asarray(previous_image.transform.origin_ras, dtype=float) + (
                    np.asarray(previous_image.transform.direction_ras, dtype=float)
                    @ (previous_xyz * np.asarray(previous_image.spacing_xyz, dtype=float))
                )
                target_xyz = np.linalg.solve(
                    np.asarray(image.transform.direction_ras, dtype=float),
                    previous_world - np.asarray(image.transform.origin_ras, dtype=float),
                ) / np.asarray(image.spacing_xyz, dtype=float)
                self.cursor[:3] = [
                    int(np.clip(round(float(value)), 0, size - 1))
                    for value, size in zip(target_xyz, image.data.shape[:3])
                ]
            else:
                self.cursor[:3] = [
                    int(np.clip(value, 0, size - 1))
                    for value, size in zip(self.cursor[:3], image.data.shape[:3])
                ]
            self.cursor[3] = int(np.clip(self.cursor[3], 0, image.frame_count - 1))
        self._last_active_image = image
        key = id(image)
        if key not in self._image_ranges:
            # Cache exact extrema; images are read-only throughout editing.
            try:
                self._image_ranges[key] = finite_intensity_range(image.data)
            except ValueError:
                self._image_ranges[key] = (0.0, 1.0)
        self._image_value_range = self._image_ranges[key]
        if key not in self._image_levels:
            sample = image.data.flat[:: max(1, image.data.size // 500_000)]
            finite = sample[np.isfinite(sample)]
            if finite.size:
                low, high = np.percentile(finite, (1.0, 99.0))
                self._image_levels[key] = (
                    float(low), float(high if high != low else low + 1.0)
                )
            else:
                self._image_levels[key] = (0.0, 1.0)
        self._levels = self._image_levels[key]
        data_low, data_high = self._image_value_range
        self.threshold_panel.set_image_range(data_low, data_high)
        self.grow_panel.set_image_range(data_low, data_high)
        self.grow_panel.set_frame_count(image.frame_count)
        self.window_level_panel.set_image_range(data_low, data_high)
        self._sync_window_controls()
        if self.threshold_panel.method_key != "manual":
            self._threshold_method_changed(self.threshold_panel.method_key)
        self._invalidate_threshold()
        if self.active_mask is None:
            match = next(
                (index for index, mask in enumerate(self.masks) if image.compatible_with(mask)),
                None,
            )
            if match is not None:
                self.mask_combo.setCurrentIndex(match)
        self._slider_axis_changed()
        self._rebuild_image_previews()
        self._sync_label_panel()
        self._sync_interpolation_panel()
        self.refresh_views(update_3d=True)
        self._update_enabled_state()

    def _ensure_cardiac_phases(self, image: Sequence4D) -> CardiacPhaseFrames | None:
        """Detect and cache cycle markers once for each loaded image sequence."""
        key = id(image)
        if key not in self._cardiac_phases:
            try:
                self._cardiac_phases[key] = detect_cardiac_phases(image.data)
            except ValueError:
                # Flat or non-periodic signals simply have no phase guide;
                # manual arbitrary label keyframes remain fully available.
                self._cardiac_phases[key] = None
            phases = self._cardiac_phases[key]
            if phases is not None:
                phase_labels = self._frame_labels.setdefault(key, {})
                for frame, phase_key, color, text_key in (
                    (
                        phases.systole_start,
                        "systole_start",
                        PHASE_LABEL_COLORS["systole_start"],
                        "frame_label_systole_start",
                    ),
                    (
                        phases.peak,
                        "peak",
                        PHASE_LABEL_COLORS["peak"],
                        "frame_label_peak",
                    ),
                    (
                        phases.diastole_start,
                        "diastole_start",
                        PHASE_LABEL_COLORS["diastole_start"],
                        "frame_label_diastole_start",
                    ),
                ):
                    frame = int(frame)
                    existing = phase_labels.get(frame)
                    # A manually named label at the same frame takes priority
                    # over the automatically detected phase marker.
                    if existing is None or existing.phase_key == phase_key:
                        phase_labels[frame] = FrameLabel(
                            frame,
                            self._tr(text_key),
                            color,
                            phase_key,
                        )
        self._sync_frame_label_timeline(image)
        return self._cardiac_phases[key]

    def _frame_labels_for_image(self, image: Sequence4D) -> dict[int, FrameLabel]:
        labels = self._frame_labels.setdefault(id(image), {})
        # Materialize global manual flags for newly loaded images as a
        # compatibility mirror, without replacing image-specific phase data.
        for frame, global_label in self._global_frame_labels.items():
            existing = labels.get(int(frame))
            if existing is None or existing.phase_key is None:
                copied = self._copy_frame_label(global_label)
                if copied is not None:
                    labels[int(frame)] = copied
        return labels

    @staticmethod
    def _copy_frame_label(label: FrameLabel | None) -> FrameLabel | None:
        if label is None:
            return None
        return FrameLabel(label.frame, label.name, label.color, label.phase_key)

    def _restore_phase_marker(self, image: Sequence4D, frame: int) -> None:
        """Restore an auto phase hidden by a global manual marker."""
        phases = self._cardiac_phases.get(id(image))
        if phases is None:
            return
        phase_labels = self._frame_labels_for_image(image)
        phase_specs = (
            (
                phases.systole_start,
                "systole_start",
                PHASE_LABEL_COLORS["systole_start"],
                "frame_label_systole_start",
            ),
            (
                phases.peak,
                "peak",
                PHASE_LABEL_COLORS["peak"],
                "frame_label_peak",
            ),
            (
                phases.diastole_start,
                "diastole_start",
                PHASE_LABEL_COLORS["diastole_start"],
                "frame_label_diastole_start",
            ),
        )
        for phase_frame, phase_key, color, text_key in phase_specs:
            if int(phase_frame) != int(frame):
                continue
            existing = phase_labels.get(int(frame))
            if existing is None:
                phase_labels[int(frame)] = FrameLabel(
                    int(frame), self._tr(text_key), color, phase_key
                )
            return

    def _set_frame_label_value(
        self,
        image: Sequence4D,
        frame: int,
        label: FrameLabel | None,
        *,
        global_scope: bool = False,
    ) -> None:
        labels = self._frame_labels_for_image(image)
        if label is None:
            labels.pop(int(frame), None)
        else:
            copied = self._copy_frame_label(label)
            if copied is not None:
                labels[int(frame)] = copied
        if global_scope:
            if label is None or label.phase_key is not None:
                self._global_frame_labels.pop(int(frame), None)
            else:
                copied = self._copy_frame_label(label)
                if copied is not None:
                    self._global_frame_labels[int(frame)] = copied
            # Keep lightweight per-image mirrors for existing integrations.
            # Never overwrite an image-specific cardiac phase marker.
            for candidate in self.images:
                candidate_labels = self._frame_labels_for_image(candidate)
                existing = candidate_labels.get(int(frame))
                if existing is not None and existing.phase_key is not None:
                    continue
                if label is None or label.phase_key is not None:
                    candidate_labels.pop(int(frame), None)
                else:
                    copied = self._copy_frame_label(label)
                    if copied is not None:
                        candidate_labels[int(frame)] = copied
            if label is None or label.phase_key is not None:
                for candidate in self.images:
                    self._restore_phase_marker(candidate, int(frame))
        if image is self.active_image:
            self._sync_frame_label_timeline(image)
            self.refresh_views()

    def _record_frame_label_change(
        self,
        image: Sequence4D,
        frame: int,
        before: FrameLabel | None,
        after: FrameLabel | None,
        *,
        global_scope: bool = False,
    ) -> None:
        self._undo_stack.append(
            FrameLabelEditCommand(
                self,
                image,
                int(frame),
                self._copy_frame_label(before),
                self._copy_frame_label(after),
                bool(global_scope),
            )
        )
        self._undo_stack = self._undo_stack[-30:]
        self._redo_stack.clear()
        self._update_enabled_state()

    def _sync_frame_label_timeline(self, image: Sequence4D | None = None) -> None:
        if not hasattr(self, "frame_label_timeline"):
            return
        image = image if image is not None else self.active_image
        if image is None:
            self.frame_label_timeline.set_frame_count(1)
            self.frame_label_timeline.set_labels(())
            if hasattr(self, "interpolation_panel"):
                self.interpolation_panel.set_frame_labels(())
            return
        labels_by_frame = dict(self._frame_labels_for_image(image))
        # Manual K-markers are global and take precedence over an automatic
        # phase marker at the same frame for every loaded image.
        labels_by_frame.update(self._global_frame_labels)
        phase_name_keys = {
            "systole_start": "frame_label_systole_start",
            "peak": "frame_label_peak",
            "diastole_start": "frame_label_diastole_start",
        }
        for label in labels_by_frame.values():
            if label.phase_key in phase_name_keys:
                label.name = self._tr(phase_name_keys[label.phase_key])
        labels = tuple(
            label
            for label in labels_by_frame.values()
            if 0 <= int(label.frame) < image.frame_count
        )
        self.frame_label_timeline.set_frame_count(image.frame_count)
        self.frame_label_timeline.set_labels(labels)
        if hasattr(self, "interpolation_panel"):
            self.interpolation_panel.set_frame_labels(labels)

        # User-edited phase colours are reflected in the X-T guide lines too.
        phase_colors = {
            label.phase_key: label.color
            for label in labels
            if label.phase_key is not None
        }
        self.temporal_view.set_phase_marker_colors(phase_colors)

    def _add_frame_label(self) -> None:
        image = self.active_image
        if image is None:
            return
        frame = int(np.clip(self.cursor[3], 0, image.frame_count - 1))
        labels = self._frame_labels_for_image(image)
        existing = self._global_frame_labels.get(frame) or labels.get(frame)
        default_name = existing.name if existing is not None else self._tr(
            "frame_label_default", frame=frame + 1
        )
        name, accepted = QInputDialog.getText(
            self,
            self._tr("frame_label_title"),
            self._tr("frame_label_name"),
            text=default_name,
        )
        if not accepted:
            return
        name = name.strip() or default_name
        new_label = FrameLabel(
            frame,
            name,
            existing.color if existing is not None else FRAME_LABEL_DEFAULT_COLOR,
            None,
        )
        labels[frame] = new_label
        self._record_frame_label_change(
            image,
            frame,
            existing,
            new_label,
            global_scope=True,
        )
        self._set_frame_label_value(image, frame, new_label, global_scope=True)
        self._sync_frame_label_timeline(image)
        self.statusBar().showMessage(
            self._tr("frame_label_added", frame=frame + 1, name=name), 2500
        )

    def _frame_label_clicked(self, frame: int) -> None:
        image = self.active_image
        if image is None:
            return
        target = int(np.clip(frame, 0, image.frame_count - 1))
        if target == self.cursor[3]:
            return
        self.cursor[3] = target
        self._clear_lasso_overlays()
        self.refresh_views()
        self._refresh_navigation_3d()

    def _change_frame_label_color(self, frame: int) -> None:
        image = self.active_image
        if image is None:
            return
        label = self._global_frame_labels.get(int(frame)) or self._frame_labels_for_image(
            image
        ).get(int(frame))
        if label is None:
            return
        color = QColorDialog.getColor(
            QColor(label.color), self, self._tr("frame_label_color")
        )
        if not color.isValid():
            return
        before = self._copy_frame_label(label)
        label.color = color.name()
        after = self._copy_frame_label(label)
        self._record_frame_label_change(
            image,
            int(frame),
            before,
            after,
            global_scope=int(frame) in self._global_frame_labels,
        )
        if int(frame) in self._global_frame_labels:
            copied_after = self._copy_frame_label(after)
            if copied_after is not None:
                self._global_frame_labels[int(frame)] = copied_after
            # Keep the active image's compatibility mirror in sync for
            # callers that inspect its per-image label map.
            self._set_frame_label_value(image, int(frame), after, global_scope=True)
        self._sync_frame_label_timeline(image)
        self.statusBar().showMessage(
            self._tr("frame_label_color_changed", frame=int(frame) + 1), 2500
        )

    def _delete_frame_label(self, frame: int) -> None:
        image = self.active_image
        if image is None:
            return
        labels = self._frame_labels_for_image(image)
        label = self._global_frame_labels.get(int(frame)) or labels.get(int(frame))
        if label is None:
            return
        global_scope = int(frame) in self._global_frame_labels
        self._record_frame_label_change(
            image, int(frame), label, None, global_scope=global_scope
        )
        self._set_frame_label_value(
            image, int(frame), None, global_scope=global_scope
        )
        self.statusBar().showMessage(
            self._tr("frame_label_deleted", frame=int(frame) + 1), 2500
        )

    def _frame_label_context_requested(self, frame: int, position: QPoint) -> None:
        image = self.active_image
        if image is None or (
            int(frame) not in self._frame_labels_for_image(image)
            and int(frame) not in self._global_frame_labels
        ):
            return
        if position is None:
            # Keep this callable without a GUI event for scripted clients/tests.
            self._change_frame_label_color(int(frame))
            return
        menu = QMenu(self)
        change_color = menu.addAction(self._tr("frame_label_change_color"))
        delete = menu.addAction(self._tr("frame_label_delete"))
        chosen = menu.exec(position)
        if chosen == change_color:
            self._change_frame_label_color(int(frame))
        elif chosen == delete:
            self._delete_frame_label(int(frame))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802 - Qt API
        if any(
            url.isLocalFile()
            and (Path(url.toLocalFile()).is_dir() or is_supported_image_path(url.toLocalFile()))
            for url in event.mimeData().urls()
        ):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802 - Qt API
        paths: list[Path] = []
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile()).expanduser().resolve()
            if path.is_dir():
                paths.extend(
                    sorted(
                        (
                            candidate
                            for candidate in path.iterdir()
                            if candidate.is_file() and is_supported_image_path(candidate)
                        ),
                        key=lambda candidate: candidate.name.lower(),
                    )
                )
            elif is_supported_image_path(path):
                paths.append(path)
        paths = list(dict.fromkeys(paths))
        if not paths:
            event.ignore()
            return
        self._import_paths(paths, prompt=len(paths) > 1)
        event.acceptProposedAction()

    def _active_mask_changed(self, _index: int) -> None:
        self.streamline_panel.set_masks(self.masks)
        self._clear_stroke()
        self._cancel_pending_contour(silent=True)
        self._clear_lasso_overlays()
        self._sync_label_panel()
        self._sync_interpolation_panel()
        self._refresh_cursor_status()
        self.refresh_views(update_3d=True)
        self._update_enabled_state()

    def _sync_interpolation_panel(self) -> None:
        mask = self.active_mask
        self.interpolation_panel.set_frame_count(
            mask.frame_count if mask is not None else 1,
            self.cursor[3],
        )
        image = self.active_image
        if image is not None:
            self._ensure_cardiac_phases(image)
        self._sync_frame_label_timeline(image)
        phases = self._cardiac_phases.get(id(image)) if image is not None else None
        self.interpolation_panel.set_detected_phases(
            (
                phases.systole_start,
                phases.peak,
                phases.diastole_start,
            )
            if phases is not None
            else None
        )

    def _label_selected(self, value: int) -> None:
        self.active_label_value = value
        self._update_enabled_state()

    def _label_visibility_changed(self, value: int, visible: bool) -> None:
        definition = self.active_labels.get(value)
        if definition is None:
            return
        definition.visible = visible
        self.refresh_views()
        self._refresh_3d()

    def _rendering_toggled(self, enabled: bool) -> None:
        self.viewer_3d.set_rendering_enabled(enabled)
        self.viewer_3d.set_lasso_enabled(self.tool == "lasso")
        if enabled:
            self._refresh_3d()

    def _render_3d_opacity_changed(self, value: int) -> None:
        self._render_3d_opacity = float(np.clip(value / 100.0, 0.0, 1.0))
        self.settings.setValue("render3d/opacity", self._render_3d_opacity)
        self.viewer_3d.set_surface_opacity(self._render_3d_opacity)
        if hasattr(self, "render_opacity_label"):
            self.render_opacity_label.setText(
                self._tr("render_opacity", value=round(self._render_3d_opacity * 100.0))
            )

    def _render_failed(self, message: str) -> None:
        self.statusBar().showMessage(self._tr("render_failed", message=message), 6000)

    def _label_opacity_changed(self, value: int, opacity: float) -> None:
        mask = self.active_mask
        definition = self.active_labels.get(value)
        if mask is None or definition is None:
            return
        definition.opacity = float(np.clip(opacity, 0.0, 1.0))
        mask.dirty = True
        self._update_mask_combo_text()
        self._refresh_label_overlays()
        self.viewer_3d.set_label_styles(
            self.active_labels, self._global_label_opacity
        )

    def _global_opacity_changed(self, opacity: float) -> None:
        self._global_label_opacity = float(np.clip(opacity, 0.0, 1.0))
        self.settings.setValue("labels/global_opacity", self._global_label_opacity)
        self._refresh_label_overlays()
        self._refresh_streamline_overlays()
        self.viewer_3d.set_label_styles(
            self.active_labels, self._global_label_opacity
        )

    def _add_label(self) -> None:
        mask = self.active_mask
        if mask is None:
            return
        definitions = self._labels_for(mask)
        suggested = 1
        while suggested in definitions:
            suggested += 1
        maximum = min(int(np.iinfo(mask.data.dtype).max), 2_147_483_647)
        value, accepted = QInputDialog.getInt(
            self, self._tr("add_label"), self._tr("label_id"), suggested, 1, maximum
        )
        if not accepted:
            return
        if value in definitions:
            self.active_label_value = value
            self._sync_label_panel()
            return
        default_name = self._tr("label_default", value=value)
        name, accepted = QInputDialog.getText(
            self, self._tr("add_label"), self._tr("label_name"), text=default_name
        )
        if not accepted:
            return
        definition = default_label(value)
        definition.name = name.strip() or default_name
        definitions[value] = definition
        mask.dirty = True
        self.active_label_value = value
        self._sync_label_panel()
        self._update_mask_combo_text()
        self._update_enabled_state()

    def _delete_label(self, value: int) -> None:
        mask = self.active_mask
        if mask is None or value not in self.active_labels:
            return
        choice = QMessageBox.question(
            self,
            self._tr("delete_label_title"),
            self._tr("delete_label_confirm", value=value),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if choice != QMessageBox.StandardButton.Yes:
            return
        indices = np.flatnonzero(mask.data == value).astype(np.intp, copy=False)
        if indices.size:
            before = mask.data.flat[indices].copy()
            after = np.zeros(indices.size, dtype=mask.data.dtype)
            mask.data.flat[indices] = after
            self._undo_stack.append(EditCommand(mask, indices, before, after, self.cursor[3]))
            self._undo_stack = self._undo_stack[-30:]
            self._redo_stack.clear()
        self.active_labels.pop(value, None)
        mask.dirty = True
        self.active_label_value = next(iter(self.active_labels), 1)
        self._sync_label_panel()
        self._update_mask_combo_text()
        self.refresh_views()
        self._refresh_3d(dirty_values={value})
        self._update_enabled_state()

    def _rename_label(self, value: int) -> None:
        mask = self.active_mask
        definition = self.active_labels.get(value)
        if mask is None or definition is None:
            return
        name, accepted = QInputDialog.getText(
            self,
            self._tr("rename_label"),
            self._tr("label_name"),
            text=definition.name,
        )
        if accepted and name.strip():
            definition.name = name.strip()
            mask.dirty = True
            self._sync_label_panel()
            self._update_mask_combo_text()

    def _change_label_color(self, value: int) -> None:
        mask = self.active_mask
        definition = self.active_labels.get(value)
        if mask is None or definition is None:
            return
        color = QColorDialog.getColor(
            QColor(*definition.color),
            self,
            self._tr("label_color"),
        )
        if not color.isValid():
            return
        rgb = (color.red(), color.green(), color.blue())
        if rgb == definition.color:
            return
        definition.color = rgb
        mask.dirty = True
        self._sync_label_panel()
        self._update_mask_combo_text()
        self._refresh_label_overlays()
        self.viewer_3d.set_label_styles(
            self.active_labels, self._global_label_opacity
        )

    def _extract_spatial(self, sequence: Sequence4D, plane: str) -> np.ndarray:
        return self._extract_spatial_data(sequence.data, plane)

    def _extract_spatial_data(self, data: np.ndarray, plane: str) -> np.ndarray:
        x, y, z, t = self.cursor
        if plane == "X-Y":
            return data[:, :, z, t]
        if plane == "X-Z":
            return data[:, y, :, t]
        return data[x, :, :, t]

    def _extract_spatial_frame(self, data: np.ndarray, plane: str) -> np.ndarray:
        x, y, z = self.cursor[:3]
        if plane == "X-Y":
            return data[:, :, z]
        if plane == "X-Z":
            return data[:, y, :]
        return data[x, :, :]

    def _extract_temporal_line(self, data: np.ndarray, mode: str) -> np.ndarray:
        x, y, z = self.cursor[:3]
        if mode == "X-T":
            return data[:, y, z]
        if mode == "Y-T":
            return data[x, :, z]
        return data[x, y, :]

    def refresh_views(self, update_3d: bool = False) -> None:
        image = self.active_image
        if image is None:
            self.viewer_3d.set_mask(None)
            self.viewer_3d.set_cursor(None)
            return
        self._ensure_cardiac_phases(image)
        self._clip_cursor()
        x, y, z, t = self.cursor
        mask = self.active_mask
        labels = self.active_labels
        show_threshold = (
            not self.threshold_dock.isHidden() and self.threshold_panel.preview.isChecked()
        )
        threshold_parameters = self._threshold_parameters() if show_threshold else None
        threshold_method = threshold_parameters[1] if threshold_parameters is not None else None
        bounds_only_threshold = threshold_method == "manual" or threshold_method in GLOBAL_METHODS
        threshold_frame = (
            self._threshold_frame(t)
            if threshold_parameters is not None and not bounds_only_threshold
            else None
        )
        applied_threshold = self._active_threshold_selection()
        for plane, view in self.slice_views.items():
            h_axis, v_axis, fixed_axis = PLANE_AXES[plane]
            image_plane = self._extract_spatial(image, plane)
            threshold_plane = None
            if threshold_parameters is not None:
                _image, method, lower, upper, radius, _signature = threshold_parameters
                threshold_plane = (
                    build_threshold_mask(image_plane, method, lower, upper, radius)
                    if bounds_only_threshold
                    else self._extract_spatial_frame(threshold_frame, plane)
                )
            view.set_slice(
                image_plane,
                self._extract_spatial(mask, plane) if mask is not None else None,
                (image.spacing_xyz[h_axis], image.spacing_xyz[v_axis]),
                self._levels,
                AXIS_NAMES[fixed_axis],
                self.cursor[fixed_axis],
                labels,
                (self.cursor[h_axis], self.cursor[v_axis]),
                threshold_plane,
                (
                    self._extract_spatial_data(applied_threshold, plane)
                    if applied_threshold is not None
                    else None
                ),
                self._global_label_opacity,
                self._applied_threshold_opacity,
            )
        mode = self.temporal_mode.currentText()
        if mode == "X-T":
            image_temporal = image.data[:, y, z, :]
            mask_temporal = mask.data[:, y, z, :] if mask is not None else None
            spacing, fixed = image.spacing_xyz[0], f"Y {y + 1}, Z {z + 1}"
        elif mode == "Y-T":
            image_temporal = image.data[x, :, z, :]
            mask_temporal = mask.data[x, :, z, :] if mask is not None else None
            spacing, fixed = image.spacing_xyz[1], f"X {x + 1}, Z {z + 1}"
        else:
            image_temporal = image.data[x, y, :, :]
            mask_temporal = mask.data[x, y, :, :] if mask is not None else None
            spacing, fixed = image.spacing_xyz[2], f"X {x + 1}, Y {y + 1}"
        threshold_temporal = None
        if threshold_parameters is not None:
            _image, method, lower, upper, radius, _signature = threshold_parameters
            if bounds_only_threshold:
                threshold_temporal = build_threshold_mask(
                    image_temporal, method, lower, upper, radius
                )
            else:
                threshold_temporal = np.zeros(image_temporal.shape, dtype=bool)
                for frame, frame_selection in self._threshold_frame_cache.items():
                    threshold_temporal[:, frame] = self._extract_temporal_line(
                        frame_selection, mode
                    )
        applied_threshold_temporal = (
            self._extract_temporal_line(applied_threshold, mode)
            if applied_threshold is not None
            else None
        )
        phases = self._cardiac_phases.get(id(image))
        phase_markers = None
        if phases is not None:
            labels_for_image = self._frame_labels_for_image(image)
            phase_markers = tuple(
                next(
                    (
                        label.frame
                        for label in labels_for_image.values()
                        if label.phase_key == phase_key
                    ),
                    None,
                )
                for phase_key in ("systole_start", "peak", "diastole_start")
            )
        self.temporal_view.set_sequence_slice(
            image_temporal,
            mask_temporal,
            mode,
            spacing,
            self._levels,
            t,
            fixed,
            labels,
            (self.cursor[TEMPORAL_AXES[mode]], t),
            threshold_temporal,
            applied_threshold_temporal,
            self._global_label_opacity,
            self._applied_threshold_opacity,
            phase_markers=phase_markers,
        )
        self._refresh_cursor_status()
        self._sync_slider()
        self._refresh_streamline_overlays()
        self.viewer_3d.set_cursor(
            tuple(self.cursor[:3]),
            spacing=image.spacing_xyz,
            origin=image.transform.origin_ras,
            direction=image.transform.direction_ras,
        )
        if update_3d:
            self._refresh_3d()
        if self._maximized_plane is None:
            self._update_image_previews()

    def _streamline_visibility_changed(self, visible: bool) -> None:
        self._streamline_visible = bool(visible)
        self.settings.setValue("streamlines/visible", self._streamline_visible)
        self._refresh_streamline_overlays()

    def _streamline_opacity_changed(self, opacity: float) -> None:
        self.streamline_panel.opacity.set_value(float(np.clip(opacity, 0.0, 1.0)))
        self.streamline_panel._display_changed()

    def _streamline_mode_changed(self) -> None:
        panel = self.streamline_panel
        if (panel.enabled.isChecked() and panel.mode_2d.currentData() == "planar"
                and (not self.streamlines.frames
                     or any(frame.planar_slices is None for frame in self.streamlines.frames.values()))):
            self._streamline_parameters_changed()
        else:
            self._refresh_streamline_overlays()

    def _streamline_parameters_changed(self) -> None:
        self._streamline_timer.stop()
        self.streamlines.cancel()
        self._streamline_dirty = True
        self._refresh_streamline_overlays()
        if self.streamline_panel.enabled.isChecked():
            self._streamline_timer.start()

    def _compute_streamlines(self, force: bool = False) -> None:
        self._streamline_timer.stop()
        panel = self.streamline_panel
        if not panel.enabled.isChecked():
            if force:
                panel.enabled.setChecked(True)
            else:
                return
        try:
            sources = panel.selected_sources()
            if any(source is None for source in sources):
                raise ValueError(self._tr("stream_inputs"))
            self._streamline_dirty = False
            self.streamlines.request(
                sources, panel.config(), panel.slab.value(), self.cursor[3], force,
                seed_mask=panel.selected_mask(), mask_labels=panel.selected_mask_labels(),
                mask_revision=self._streamline_mask_revision, planar=panel.planar_config(),
            )
        except ValueError as error:
            self._streamline_dirty = True
            self.streamlines.clear()
            panel.set_progress(0, 0, str(error))
        self._refresh_streamline_overlays()

    def _clear_streamline_cache(self) -> None:
        self._streamline_timer.stop()
        self.streamline_panel.enabled.setChecked(False)
        self.streamlines.clear_disk()
        self._streamline_dirty = True
        self.streamline_panel.set_progress(0, 0, self._tr("stream_cleared"))
        self._refresh_streamline_overlays()

    def _refresh_streamline_overlays(self) -> None:
        panel = self.streamline_panel
        reference, image = self.streamlines.reference, self.active_image
        present = panel.enabled.isChecked()
        self.label_panel.set_streamline_display(present, self._streamline_visible, panel.opacity.value())
        self.label_panel.setEnabled(self.active_mask is not None or present)
        self.label_panel.add_button.setEnabled(self.active_mask is not None)
        enabled = present and self._streamline_visible and not self._streamline_dirty
        compatible = (enabled and reference is not None and image is not None
                      and reference.spatially_compatible_with(image)
                      and (self.streamlines.frame_count == 1
                           or image.frame_count in (1, self.streamlines.frame_count)))
        index = min(self.cursor[3], max(0, self.streamlines.frame_count - 1))
        frame = self.streamlines.frames.get(index) if compatible else None
        style = panel.display_style()
        style["opacity"] *= self._global_label_opacity
        planar_mode = panel.mode_2d.currentData() == "planar"
        slice_sets = (frame.planar_slices if planar_mode else frame.slices) if frame is not None else None
        for plane, view in self.slice_views.items():
            visible = (slice_sets is not None and panel.show_2d.isChecked()
                       and not self._labels_hidden_held)
            view.streamline_overlay.setVisible(visible)
            if visible:
                fixed = PLANE_AXES[plane][2]
                slice_index = self.cursor[fixed]
                view.streamline_overlay.set_segments(
                    slice_sets[plane].at(slice_index),
                    key=(self.streamlines.signature, index, slice_index, planar_mode), **style,
                )
        if frame is not None and panel.show_3d.isChecked():
            self.viewer_3d.set_streamlines(
                frame, key=(self.streamlines.signature, index), scene_key=id(reference),
                scene_bounds=self._mask_scene_bounds(reference),
                width=style["width"], opacity=style["opacity"], speed_max=style["speed_max"],
                speed_unit=panel.speed_unit(), min_speed=style["min_speed"], colormap=style["colormap"],
            )
        else:
            self.viewer_3d.set_streamlines(None)
        if enabled and reference is not None and image is not None and not compatible:
            panel.status.setText(self._tr("stream_grid_mismatch"))
        elif frame is not None and len(self.streamlines.frames) == self.streamlines.frame_count:
            panel.set_progress(len(self.streamlines.frames), self.streamlines.frame_count,
                               panel._progress[2])

    def _refresh_3d(
        self,
        immediate: bool = False,
        dirty_values: set[int] | frozenset[int] | None = None,
    ) -> None:
        mask = self.active_mask
        if dirty_values is not None and mask is self.streamline_panel.selected_mask():
            self._streamline_mask_revision += 1
            self._streamline_parameters_changed()
        if mask is None:
            self.viewer_3d.set_mask(None)
            return
        self.viewer_3d.set_mask(
            mask.data[:, :, :, self.cursor[3]],
            labels=self.active_labels,
            spacing=mask.spacing_xyz,
            origin=mask.transform.origin_ras,
            direction=mask.transform.direction_ras,
            immediate=immediate,
            global_opacity=self._global_label_opacity,
            dirty_values=dirty_values,
            cache_key=(id(mask), self.cursor[3]),
            scene_key=self._mask_scene_key(mask),
            scene_bounds=self._mask_scene_bounds(mask),
        )

    def _refresh_navigation_3d(self) -> None:
        mask = self.active_mask
        if mask is None:
            self.viewer_3d.set_mask(None)
            return
        self.viewer_3d.set_mask(
            mask.data[:, :, :, self.cursor[3]],
            labels=self.active_labels,
            spacing=mask.spacing_xyz,
            origin=mask.transform.origin_ras,
            direction=mask.transform.direction_ras,
            immediate=False,
            global_opacity=self._global_label_opacity,
            cache_key=(id(mask), self.cursor[3]),
            scene_key=self._mask_scene_key(mask),
            scene_bounds=self._mask_scene_bounds(mask),
            interactive=True,
        )

    @staticmethod
    def _mask_scene_key(mask: Sequence4D) -> tuple[object, ...]:
        """以空间网格而非时间帧标识一个固定的 3D 相机参考系。"""
        return (
            id(mask),
            tuple(map(int, mask.data.shape[:3])),
            tuple(map(float, mask.spacing_xyz)),
            tuple(map(float, mask.transform.origin_ras)),
            tuple(map(float, np.asarray(mask.transform.direction_ras).ravel())),
        )

    @staticmethod
    def _mask_scene_bounds(mask: Sequence4D) -> tuple[float, float, float, float, float, float]:
        """返回覆盖整个空间网格的 RAS 轴对齐边界，供各时间帧共用相机。"""
        shape = np.asarray(mask.data.shape[:3], dtype=float)
        lower = np.full(3, -0.5, dtype=float)
        upper = shape - 0.5
        voxel_corners = np.asarray(
            [
                (x, y, z)
                for x in (lower[0], upper[0])
                for y in (lower[1], upper[1])
                for z in (lower[2], upper[2])
            ],
            dtype=float,
        )
        world_corners = np.asarray(mask.transform.origin_ras, dtype=float) + (
            np.asarray(mask.transform.direction_ras, dtype=float)
            @ (voxel_corners * np.asarray(mask.spacing_xyz, dtype=float)).T
        ).T
        minimum, maximum = world_corners.min(axis=0), world_corners.max(axis=0)
        return (
            float(minimum[0]),
            float(maximum[0]),
            float(minimum[1]),
            float(maximum[1]),
            float(minimum[2]),
            float(maximum[2]),
        )

    def _refresh_label_overlays(self) -> None:
        mask = self.active_mask
        if mask is None:
            return
        labels = self.active_labels
        applied = self._active_threshold_selection()
        for plane, view in self.slice_views.items():
            view.set_mask_overlay(
                self._extract_spatial(mask, plane),
                labels,
                global_opacity=self._global_label_opacity,
            )
            view.set_applied_threshold_overlay(
                self._extract_spatial_data(applied, plane) if applied is not None else None,
                self._applied_threshold_opacity * self._global_label_opacity,
            )
        mode = self.temporal_mode.currentText()
        view = self.temporal_view
        view.set_mask_overlay(
            self._extract_temporal_line(mask.data, mode),
            labels,
            global_opacity=self._global_label_opacity,
        )
        view.set_applied_threshold_overlay(
            self._extract_temporal_line(applied, mode) if applied is not None else None,
            self._applied_threshold_opacity * self._global_label_opacity,
        )
        if self._maximized_plane is None:
            self._update_image_previews(labels_only=True)

    def _stroke_started(
        self, plane: str, h: int, v: int, temporary_erase: bool = False
    ) -> None:
        mask = self.active_mask
        effective_tool = "eraser" if temporary_erase else self.tool
        if self._picker_held and not temporary_erase:
            self._pick_label(plane, h, v, show_background=False)
            return
        if not temporary_erase and effective_tool == "picker":
            self._pick_label(plane, h, v)
            return
        if not temporary_erase and effective_tool == "grow" and plane in TEMPORAL_AXES:
            self.statusBar().showMessage(self._tr("grow_temporal"), 3000)
            return
        if (
            mask is None
            or not self.active_labels
            or not self._valid_plane_point(plane, h, v)
            or (effective_tool == "contour" and self._pending_contour is not None)
        ):
            return
        if temporary_erase and self._pending_contour is not None:
            self._cancel_pending_contour(silent=True)
        self._clear_lasso_overlays()
        self._stroke_mask = mask
        self._stroke_tool = effective_tool
        self._stroke_label_value = self.active_label_value
        self._mark_held_edit_mode_shortcuts_used_for_stroke()
        self._stroke_ignore_threshold = self._threshold_bypass_active()
        self._stroke_frame = self.cursor[3]
        self._stroke_threshold_frame = (
            self._stroke_frame
            if plane in PLANE_AXES
            and self._effective_edit_mode() == "all_frames_current_threshold"
            else None
        )
        self._stroke_context = self._plane_context(plane)
        self._stroke_bounds = None
        if self._stroke_tool == "grow":
            self._start_grow_stroke(plane, h, v)
            return
        if plane in TEMPORAL_AXES:
            self._stroke_frames = tuple(range(mask.frame_count))
        else:
            self._stroke_frames = self._spatial_edit_frames(
                mask, effective_tool, self._stroke_frame
            )
        self._stroke_snapshot_bounds = None
        if effective_tool in {"brush", "eraser"}:
            bounds = [slice(0, length) for length in mask.shape_xyz]
            if plane in PLANE_AXES:
                fixed_axis = PLANE_AXES[plane][2]
                fixed = self._stroke_context[0]
                bounds[fixed_axis] = slice(fixed, fixed + 1)
            else:
                spatial_axis = TEMPORAL_AXES[plane]
                for axis, fixed in zip(
                    (axis for axis in range(3) if axis != spatial_axis),
                    self._stroke_context,
                ):
                    bounds[axis] = slice(fixed, fixed + 1)
            self._stroke_snapshot_bounds = tuple(bounds)
        self._stroke_before = capture_frames(
            mask, self._stroke_frames, self._stroke_snapshot_bounds
        )
        self._contour = [(h, v)]
        if self._stroke_tool == "contour":
            self._view_for_plane(plane).set_contour(self._contour)
        elif self._stroke_tool == "lasso":
            self._view_for_plane(plane).set_lasso(self._contour)
        else:
            self._paint_to(plane, h, v)

    def _stroke_moved(
        self, plane: str, h: int, v: int, _temporary_erase: bool = False
    ) -> None:
        if (
            self._stroke_mask is None
            or (self._stroke_before is None and self._stroke_tool != "grow")
            or not self._valid_plane_point(plane, h, v)
        ):
            return
        if self._contour and self._contour[-1] == (h, v):
            return
        if self._stroke_tool in {"contour", "lasso"}:
            if not self._contour or self._contour[-1] != (h, v):
                self._contour.extend(raster_line(self._contour[-1], (h, v))[1:])
                if self._stroke_tool == "contour":
                    self._view_for_plane(plane).set_contour(self._contour)
                else:
                    self._view_for_plane(plane).set_lasso(self._contour)
        elif self._stroke_tool == "grow":
            self._append_grow_stroke(plane, h, v)
        else:
            self._paint_to(plane, h, v)

    def _stroke_finished(
        self, plane: str, h: int, v: int, _temporary_erase: bool = False
    ) -> None:
        mask, before = self._stroke_mask, self._stroke_before
        if mask is None or (before is None and self._stroke_tool != "grow"):
            return
        if self._stroke_tool == "contour":
            if self._valid_plane_point(plane, h, v) and self._contour[-1] != (h, v):
                self._contour.extend(raster_line(self._contour[-1], (h, v))[1:])
            self._pending_contour = PendingContour(
                mask,
                plane,
                self._stroke_context,
                self._stroke_frames,
                before,
                self._stroke_frame,
                list(self._contour),
                self.active_label_value,
                self._stroke_ignore_threshold,
                self._stroke_threshold_frame,
            )
            self._clear_stroke(keep_contour=True)
            self.statusBar().showMessage(self._tr("contour_pending"), 6000)
            return
        if self._stroke_tool == "lasso":
            if self._valid_plane_point(plane, h, v) and self._contour[-1] != (h, v):
                self._contour.extend(raster_line(self._contour[-1], (h, v))[1:])
            self._view_for_plane(plane).set_lasso(self._contour)
            self._last_lasso_plane = plane
            changed = self._apply_lasso_to_planes(mask, plane, self._contour)
            self._refresh_stroke_overlays()
            self._commit_stroke(mask, before)
            self._clear_lasso_overlays()
            self.statusBar().showMessage(
                self._tr(
                    "lasso_applied" if changed else "lasso_no_changes",
                    count=changed,
                ),
                4500,
            )
            return
        if self._stroke_tool == "grow":
            if self._valid_plane_point(plane, h, v):
                self._append_grow_stroke(plane, h, v)
            self._finish_grow_stroke(mask)
            return
        if self._valid_plane_point(plane, h, v) and (
            not self._contour or self._contour[-1] != (h, v)
        ):
            self._paint_to(plane, h, v)
        self._commit_stroke(mask, before)

    def _apply_lasso_to_planes(
        self,
        mask: Sequence4D,
        plane: str,
        points: list[tuple[int, int]],
    ) -> int:
        if plane in TEMPORAL_AXES:
            planes = [self._mutable_plane(mask, plane, None, self._stroke_context)]
        else:
            planes = [
                self._mutable_plane(mask, plane, frame, self._stroke_context)
                for frame in self._stroke_frames
            ]
        if not planes:
            return 0
        selection = polygon_selection(planes[0].shape, points)
        allowed_planes = self._editing_threshold_planes(
            plane,
            self._stroke_frames,
            self._stroke_context,
            self._stroke_ignore_threshold,
            self._stroke_threshold_frame,
        )
        source = self.lasso_panel.source_value(self.active_label_value)
        target = (
            self.lasso_panel.target_value
            if self.lasso_panel.operation_key == "replace"
            else 0
        )
        if source is not None and source == target:
            self.statusBar().showMessage(self._tr("lasso_same_label"), 4000)
            return 0
        return sum(
            transform_selected_labels(
                plane_data,
                selection
                if allowed is None
                else selection & np.asarray(allowed, dtype=bool),
                target,
                source,
            )
            for plane_data, allowed in zip(planes, allowed_planes)
        )

    def _lasso_3d_started(self) -> None:
        if self.tool != "lasso":
            return
        for view in [*self.slice_views.values(), self.temporal_view]:
            view.set_lasso([])
        mask = self.active_mask
        if mask is None:
            return
        self._mark_held_edit_mode_shortcuts_used_for_stroke()
        self._lasso_3d_ignore_threshold = self._threshold_bypass_active()
        self._lasso_3d_mask = mask
        self._lasso_3d_focus_frame = self.cursor[3]
        self._lasso_3d_threshold_frame = (
            self._lasso_3d_focus_frame
            if self._effective_edit_mode() == "all_frames_current_threshold"
            else None
        )
        self._lasso_3d_frames = self._spatial_edit_frames(
            mask, "lasso", self._lasso_3d_focus_frame
        )
        self._lasso_3d_before = capture_frames(mask, self._lasso_3d_frames)

    def _lasso_3d_finished(self, points: object) -> None:
        mask = self._lasso_3d_mask
        before = self._lasso_3d_before
        if mask is None or before is None or mask is not self.active_mask:
            self._clear_lasso_3d_state()
            return
        point_list = [(float(x), float(y)) for x, y in list(points)]
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            selection = self.viewer_3d.lasso_voxel_mask(
                tuple(mask.data.shape[:3]),
                point_list,
                spacing=mask.spacing_xyz,
                origin=mask.transform.origin_ras,
                direction=mask.transform.direction_ras,
            )
            source = self.lasso_panel.source_value(self.active_label_value)
            target = (
                self.lasso_panel.target_value
                if self.lasso_panel.operation_key == "replace"
                else 0
            )
            if source is not None and source == target:
                self.statusBar().showMessage(self._tr("lasso_same_label"), 4000)
                changed = 0
            else:
                threshold_enabled = (
                    not self._lasso_3d_ignore_threshold
                    and self._applied_threshold_is_active()
                )
                if threshold_enabled and self._lasso_3d_threshold_frame is not None:
                    selection = selection & self._active_threshold_frame(
                        self._lasso_3d_threshold_frame
                    )
                    threshold_enabled = False
                selections = (
                    [selection] * len(self._lasso_3d_frames)
                    if not threshold_enabled
                    else (
                        selection
                        & np.asarray(self._active_threshold_frame(frame), dtype=bool)
                        for frame in self._lasso_3d_frames
                    )
                )
                changed = sum(
                    transform_selected_labels(mask.data[..., frame], frame_selection, target, source)
                    for frame, frame_selection in zip(
                        self._lasso_3d_frames, selections
                    )
                )
        except Exception as error:
            restore_frames(mask, self._lasso_3d_frames, before)
            self._clear_lasso_3d_state()
            self.viewer_3d.clear_lasso()
            QMessageBox.critical(self, self._tr("lasso_failed"), str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
        command = build_edit_command(
            mask,
            self._lasso_3d_frames,
            before,
            self._lasso_3d_focus_frame,
        )
        if command is not None:
            mask.dirty = True
            self._undo_stack.append(command)
            self._undo_stack = self._undo_stack[-30:]
            self._redo_stack.clear()
        self._clear_lasso_3d_state()
        self.viewer_3d.clear_lasso()
        self._update_mask_combo_text()
        self.refresh_views()
        if command is not None:
            self._refresh_3d(dirty_values=command.changed_label_values())
        self._update_enabled_state()
        self.statusBar().showMessage(
            self._tr("lasso_applied" if changed else "lasso_no_changes", count=changed),
            4500,
        )

    def _clear_lasso_3d_state(self) -> None:
        self._lasso_3d_mask = None
        self._lasso_3d_frames = ()
        self._lasso_3d_before = None
        self._lasso_3d_threshold_frame = None
        self._lasso_3d_ignore_threshold = False

    def _start_grow_stroke(self, plane: str, h: int, v: int) -> None:
        self._clear_grow_stroke_preview()
        self._grow_stroke_seeds.clear()
        self._grow_stroke_last_point = None
        self._grow_stroke_diameter_mm = float(self.brush_diameter.value())
        self._grow_stroke_shape = str(self.brush_shape.currentData())
        self._grow_stroke_seed_limit_exceeded = False
        # The selection and bypass state are gesture-local so a changing panel
        # cannot make the visible footprint disagree with the submitted seeds.
        self._grow_stroke_threshold_selection = (
            None
            if self._stroke_ignore_threshold
            else self._active_threshold_selection()
        )
        h_axis, v_axis, _ = PLANE_AXES[plane]
        image = self.active_image
        if image is not None:
            self._grow_stroke_preview = np.zeros(
                (image.data.shape[h_axis], image.data.shape[v_axis]), dtype=bool
            )
            self._grow_stroke_preview_plane = plane
        self._append_grow_stroke(plane, h, v)

    def _clear_grow_stroke_preview(self) -> None:
        self._grow_stroke_preview = None
        self._grow_stroke_preview_plane = None
        if not hasattr(self, "slice_views"):
            return
        for view in self.slice_views.values():
            view.set_region_grow_preview(None)

    def _grow_footprint_offsets(
        self, plane: str, spacing: tuple[float, float]
    ) -> np.ndarray:
        key = (plane, self._grow_stroke_shape, self._grow_stroke_diameter_mm, spacing)
        cached = self._grow_footprint_offset_cache.get(key)
        if cached is not None:
            return cached
        radius_mm = self._grow_stroke_diameter_mm / 2.0
        radius_converter = np.floor if self._grow_stroke_shape == "square" else np.ceil
        h_radius = int(radius_converter(radius_mm / spacing[0]))
        v_radius = int(radius_converter(radius_mm / spacing[1]))
        if (2 * h_radius + 1) * (2 * v_radius + 1) > MAX_GROW_STROKE_SEEDS:
            return np.empty((0, 2), dtype=np.intp)
        horizontal, vertical = np.mgrid[-h_radius : h_radius + 1, -v_radius : v_radius + 1]
        if self._grow_stroke_shape == "square":
            selected = np.ones(horizontal.shape, dtype=bool)
        else:
            selected = (
                (horizontal * spacing[0]) ** 2 + (vertical * spacing[1]) ** 2
                <= radius_mm**2
            )
        offsets = np.column_stack((horizontal[selected], vertical[selected])).astype(
            np.intp, copy=False
        )
        self._grow_footprint_offset_cache[key] = offsets
        return offsets

    def _append_grow_stroke(self, plane: str, h: int, v: int) -> None:
        image = self.active_image
        if image is None or plane not in PLANE_AXES:
            return
        start = self._grow_stroke_last_point or (h, v)
        spacing = self._editing_spacing(plane, image)
        offsets = self._grow_footprint_offsets(plane, spacing)
        if not offsets.size:
            self._grow_stroke_seed_limit_exceeded = True
            return
        x_size, y_size, z_size = image.data.shape[:3]
        frame = self._stroke_frame
        preview = (
            self._grow_stroke_preview
            if self._grow_stroke_preview_plane == plane
            else None
        )
        for point_h, point_v in raster_line(start, (h, v)):
            coordinates = offsets + np.asarray((point_h, point_v), dtype=np.intp)
            voxels = np.empty((coordinates.shape[0], 4), dtype=np.intp)
            if plane == "X-Y":
                voxels[:, 0:2] = coordinates
                voxels[:, 2] = self._stroke_context[0]
            elif plane == "X-Z":
                voxels[:, 0] = coordinates[:, 0]
                voxels[:, 1] = self._stroke_context[0]
                voxels[:, 2] = coordinates[:, 1]
            else:
                voxels[:, 0] = self._stroke_context[0]
                voxels[:, 1:3] = coordinates
            voxels[:, 3] = frame
            valid = (
                (voxels[:, 0] >= 0)
                & (voxels[:, 0] < x_size)
                & (voxels[:, 1] >= 0)
                & (voxels[:, 1] < y_size)
                & (voxels[:, 2] >= 0)
                & (voxels[:, 2] < z_size)
            )
            valid_voxels = voxels[valid]
            valid_coordinates = coordinates[valid]
            selection = self._grow_stroke_threshold_selection
            if selection is not None and valid_voxels.size:
                threshold_valid = selection[
                    tuple(valid_voxels[:, axis] for axis in range(4))
                ]
                valid_voxels = valid_voxels[threshold_valid]
                valid_coordinates = valid_coordinates[threshold_valid]
            if preview is not None:
                preview[valid_coordinates[:, 0], valid_coordinates[:, 1]] = True
            self._grow_stroke_seeds.update(map(tuple, valid_voxels))
            if len(self._grow_stroke_seeds) > MAX_GROW_STROKE_SEEDS:
                self._grow_stroke_seed_limit_exceeded = True
                return
        self._grow_stroke_last_point = (h, v)
        if preview is not None:
            self.slice_views[plane].set_region_grow_preview(preview)

    def _finish_grow_stroke(self, mask: Sequence4D) -> None:
        image = self.active_image
        if image is None or mask is not self.active_mask:
            self._clear_stroke()
            return
        if self._grow_stroke_seed_limit_exceeded:
            self._clear_stroke()
            self.statusBar().showMessage(self._tr("grow_seed_limit"), 5000)
            return
        selection = self._grow_stroke_threshold_selection
        config = RegionGrowConfig(
            tolerance=float(self.grow_panel.tolerance.value()),
            max_displacement_mm=float(self.grow_panel.max_displacement.value()),
            motion_smoothness=float(self.grow_panel.motion_smoothness.value()),
            max_motion_change_mm=float(self.grow_panel.max_motion_change.value()),
            temporal_radius=(
                None
                if self.grow_panel.all_frames.isChecked()
                else int(self.grow_panel.frames_each_side.value())
            ),
            replace_other_labels=self.grow_panel.replace_other_labels.isChecked(),
            inward_only=self.grow_panel.inward_only.isChecked(),
        )
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = grow_region_4d(
                image.data,
                mask.data,
                np.asarray(sorted(self._grow_stroke_seeds), dtype=np.intp),
                active_label=self._stroke_label_value,
                spacing_xyz=mask.spacing_xyz,
                t0=self._stroke_frame,
                config=config,
                threshold_mask=selection,
            )
        except Exception as error:
            self._clear_stroke()
            QMessageBox.critical(self, self._tr("grow_failed"), str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
        if result.aborted:
            self._clear_stroke()
            self.statusBar().showMessage(self._tr("grow_limit"), 5000)
            return
        coordinates = result.accepted_voxels
        if not coordinates.size:
            self._clear_stroke()
            self.statusBar().showMessage(self._tr("grow_no_changes"), 3500)
            return
        coordinate_tuple = tuple(coordinates[:, axis] for axis in range(4))
        before_values = mask.data[coordinate_tuple].copy()
        changed = before_values != self._stroke_label_value
        if not np.any(changed):
            self._clear_stroke()
            self.statusBar().showMessage(self._tr("grow_no_changes"), 3500)
            return
        changed_coordinates = coordinates[changed]
        changed_tuple = tuple(changed_coordinates[:, axis] for axis in range(4))
        after_values = np.full(
            changed_coordinates.shape[0], self._stroke_label_value, dtype=mask.data.dtype
        )
        mask.data[changed_tuple] = after_values
        command = EditCommand(
            mask=mask,
            flat_indices=np.ravel_multi_index(
                changed_tuple, mask.data.shape
            ).astype(np.intp, copy=False),
            before_values=before_values[changed],
            after_values=after_values,
            focus_frame=self._stroke_frame,
        )
        mask.dirty = True
        self._undo_stack.append(command)
        self._undo_stack = self._undo_stack[-30:]
        self._redo_stack.clear()
        self._clear_stroke()
        self._update_mask_combo_text()
        self.refresh_views()
        self._refresh_3d(dirty_values=command.changed_label_values())
        self._update_enabled_state()
        sources = ", ".join(
            f"{value}: {count}" for value, count in sorted(result.source_label_counts.items())
        )
        self.statusBar().showMessage(
            self._tr(
                "grow_applied",
                added=result.added_voxel_count,
                replaced=result.replaced_voxel_count,
                sources=sources or self._tr("grow_none"),
            ),
            6000,
        )

    def _paint_to(self, plane: str, h: int, v: int) -> None:
        mask, image = self._stroke_mask, self.active_image
        if mask is None or image is None:
            return
        value = 0 if self._stroke_tool == "eraser" else self._stroke_label_value
        spacing = self._editing_spacing(plane, image)
        if plane in TEMPORAL_AXES:
            planes = [self._mutable_plane(mask, plane, None, self._stroke_context)]
        else:
            planes = [
                self._mutable_plane(mask, plane, frame, self._stroke_context)
                for frame in self._stroke_frames
            ]
        allowed_planes = self._editing_threshold_planes(
            plane,
            self._stroke_frames,
            self._stroke_context,
            self._stroke_ignore_threshold,
            self._stroke_threshold_frame,
        )
        if self._stroke_tool == "eraser":
            allowed_planes = [
                plane_data == self._stroke_label_value
                if allowed is None
                else np.asarray(allowed, dtype=bool)
                & (plane_data == self._stroke_label_value)
                for plane_data, allowed in zip(planes, allowed_planes)
            ]
        operation = apply_disk if self.brush_shape.currentData() == "round" else apply_square
        radius_mm = self.brush_diameter.value() / 2.0
        start_h, start_v = self._contour[-1] if self._contour else (h, v)
        points = raster_line((start_h, start_v), (h, v))
        dirty_bounds = None
        for plane_data, allowed in zip(planes, allowed_planes):
            for target_point in points:
                affected = operation(
                    plane_data,
                    target_point,
                    radius_mm,
                    spacing,
                    value,
                    allowed=allowed,
                )
                if affected is not None:
                    bounds = self._include_stroke_bounds(plane, affected)
                    dirty_bounds = bounds if dirty_bounds is None else tuple(
                        slice(min(old.start, new.start), max(old.stop, new.stop))
                        for old, new in zip(dirty_bounds, bounds)
                    )
        if not self._contour or self._contour[-1] != (h, v):
            self._contour.append((h, v))
        if dirty_bounds is not None:
            self._refresh_stroke_overlays(dirty_bounds)

    def _refresh_stroke_overlays(
        self, spatial_bounds: tuple[slice, slice, slice] | None = None,
    ) -> None:
        mask = self._stroke_mask
        if mask is None:
            return
        labels = self._labels_for(mask)
        visible_planes = (*PLANE_AXES, self.temporal_mode.currentText())
        for plane in visible_planes:
            frame = None if plane in TEMPORAL_AXES else self._stroke_frame
            context = self._plane_context(plane)
            region = None
            if spatial_bounds is not None:
                if plane in PLANE_AXES:
                    horizontal, vertical, fixed = PLANE_AXES[plane]
                    if not spatial_bounds[fixed].start <= context[0] < spatial_bounds[fixed].stop:
                        continue
                    region = (spatial_bounds[horizontal], spatial_bounds[vertical])
                else:
                    axis = TEMPORAL_AXES[plane]
                    fixed_axes = (index for index in range(3) if index != axis)
                    if any(
                        not spatial_bounds[index].start <= position < spatial_bounds[index].stop
                        for index, position in zip(fixed_axes, context)
                    ):
                        continue
                    region = (
                        spatial_bounds[axis],
                        slice(min(self._stroke_frames), max(self._stroke_frames) + 1),
                    )
            mask_plane = self._array_plane(mask.data, plane, frame, context)
            self._view_for_plane(plane).set_mask_overlay(
                mask_plane, labels, global_opacity=self._global_label_opacity,
                dirty_bounds=region,
            )
        if self._maximized_plane is None:
            self._update_image_previews(labels_only=True)

    def _include_stroke_bounds(
        self, plane: str, affected: tuple[slice, slice]
    ) -> tuple[slice, slice, slice]:
        horizontal, vertical = affected
        context = self._stroke_context
        if plane == "X-Y":
            bounds = (horizontal, vertical, slice(context[0], context[0] + 1))
        elif plane == "X-Z":
            bounds = (horizontal, slice(context[0], context[0] + 1), vertical)
        elif plane == "Y-Z":
            bounds = (slice(context[0], context[0] + 1), horizontal, vertical)
        elif plane == "X-T":
            bounds = (
                horizontal,
                slice(context[0], context[0] + 1),
                slice(context[1], context[1] + 1),
            )
        elif plane == "Y-T":
            bounds = (
                slice(context[0], context[0] + 1),
                horizontal,
                slice(context[1], context[1] + 1),
            )
        else:
            bounds = (
                slice(context[0], context[0] + 1),
                slice(context[1], context[1] + 1),
                horizontal,
            )
        if self._stroke_bounds is None:
            self._stroke_bounds = bounds
        else:
            self._stroke_bounds = tuple(
                slice(min(current.start, update.start), max(current.stop, update.stop))
                for current, update in zip(self._stroke_bounds, bounds)
            )
        return bounds

    def _confirm_contour(self, plane: str) -> None:
        pending = self._pending_contour
        if pending is None:
            return
        if pending.plane != plane:
            self.statusBar().showMessage(self._tr("contour_wrong_view"), 4000)
            return
        value = pending.label_value
        if plane in TEMPORAL_AXES:
            planes = [self._mutable_plane(pending.mask, plane, None, pending.context)]
        else:
            planes = [
                self._mutable_plane(pending.mask, plane, frame, pending.context)
                for frame in pending.frames
            ]
        allowed_planes = self._editing_threshold_planes(
            plane,
            pending.frames,
            pending.context,
            pending.ignore_threshold,
            pending.threshold_frame,
        )
        for plane_data, allowed in zip(planes, allowed_planes):
            original = plane_data.copy() if allowed is not None else None
            fill_polygon(plane_data, pending.points, value)
            if allowed is not None and original is not None:
                plane_data[~allowed] = original[~allowed]
        command = build_edit_command(
            pending.mask, pending.frames, pending.before, pending.focus_frame
        )
        if command is not None:
            pending.mask.dirty = True
            self._undo_stack.append(command)
            self._undo_stack = self._undo_stack[-30:]
            self._redo_stack.clear()
        self._view_for_plane(plane).set_contour([])
        self._pending_contour = None
        self._update_mask_combo_text()
        self.refresh_views()
        if command is not None:
            self._refresh_3d(dirty_values=command.changed_label_values())
        self._update_enabled_state()

    def _commit_stroke(self, mask: Sequence4D, before: np.ndarray) -> None:
        command = build_edit_command(
            mask,
            self._stroke_frames,
            before,
            self._stroke_frame,
            spatial_bounds=self._stroke_bounds,
            snapshot_bounds=self._stroke_snapshot_bounds,
        )
        if command is not None:
            mask.dirty = True
            self._undo_stack.append(command)
            self._undo_stack = self._undo_stack[-30:]
            self._redo_stack.clear()
        self._clear_stroke()
        if command is not None:
            self._update_mask_combo_text()
            self._refresh_3d(dirty_values=command.changed_label_values())
        self._update_enabled_state()

    def _clear_stroke(self, keep_contour: bool = False) -> None:
        self._stroke_before = None
        self._stroke_mask = None
        self._stroke_frames = ()
        self._stroke_context = ()
        self._stroke_bounds = None
        self._stroke_snapshot_bounds = None
        self._stroke_tool = self.tool
        self._stroke_label_value = self.active_label_value
        self._stroke_ignore_threshold = False
        self._stroke_threshold_frame = None
        self._grow_stroke_seeds.clear()
        self._grow_stroke_last_point = None
        self._grow_stroke_seed_limit_exceeded = False
        self._grow_stroke_threshold_selection = None
        self._clear_grow_stroke_preview()
        if not keep_contour:
            self._contour = []

    def _spatial_edit_frames(
        self, mask: Sequence4D, tool: str, focus_frame: int
    ) -> tuple[int, ...]:
        if self._all_frames_edit_active():
            return tuple(range(mask.frame_count))
        return (focus_frame,)

    def _editing_threshold_planes(
        self,
        plane: str,
        frames: tuple[int, ...],
        context: tuple[int, ...],
        ignore_threshold: bool,
        reference_frame: int | None,
    ) -> list[np.ndarray | None]:
        if ignore_threshold or not self._applied_threshold_is_active():
            return [None] * (1 if plane in TEMPORAL_AXES else len(frames))
        if plane in TEMPORAL_AXES:
            return [
                self._array_plane(self._active_threshold_selection(), plane, None, context)
            ]
        if reference_frame is not None:
            # Share the source selection, including voxels already labeled in
            # that frame, instead of broadcasting only its changed voxels.
            allowed = self._array_spatial_frame(
                self._active_threshold_frame(reference_frame), plane, context
            )
            return [allowed] * len(frames)
        return [
            self._array_spatial_frame(self._active_threshold_frame(frame), plane, context)
            for frame in frames
        ]

    def _cancel_pending_contour(self, silent: bool = False) -> None:
        if self._pending_contour is None:
            return
        self._view_for_plane(self._pending_contour.plane).set_contour([])
        self._pending_contour = None
        self._contour = []
        if not silent:
            self.statusBar().showMessage(self._tr("contour_cancelled"), 3000)

    def _clear_lasso_overlays(self) -> None:
        for view in [*self.slice_views.values(), self.temporal_view]:
            view.set_lasso([])
        self.viewer_3d.clear_lasso()
        self._last_lasso_plane = None

    def _cancel_active_selection(self) -> None:
        self._cancel_pending_contour()
        if self._stroke_tool == "grow" and self._stroke_mask is not None:
            self._clear_stroke()
        elif self._stroke_tool == "lasso" and self._stroke_before is not None:
            self._clear_stroke()
        else:
            self._clear_grow_stroke_preview()
        self._clear_lasso_3d_state()
        self._clear_lasso_overlays()

    def _plane_context(self, plane: str) -> tuple[int, ...]:
        x, y, z = self.cursor[:3]
        return {
            "X-Y": (z,),
            "X-Z": (y,),
            "Y-Z": (x,),
            "X-T": (y, z),
            "Y-T": (x, z),
            "Z-T": (x, y),
        }[plane]

    def _mutable_plane(
        self,
        mask: Sequence4D,
        plane: str,
        frame: int | None,
        context: tuple[int, ...],
    ) -> np.ndarray:
        return self._array_plane(mask.data, plane, frame, context)

    def _array_plane(
        self,
        data: np.ndarray,
        plane: str,
        frame: int | None,
        context: tuple[int, ...],
    ) -> np.ndarray:
        if plane == "X-Y":
            return data[:, :, context[0], frame]
        if plane == "X-Z":
            return data[:, context[0], :, frame]
        if plane == "Y-Z":
            return data[context[0], :, :, frame]
        if plane == "X-T":
            return data[:, context[0], context[1], :]
        if plane == "Y-T":
            return data[context[0], :, context[1], :]
        return data[context[0], context[1], :, :]

    def _array_spatial_frame(
        self, data: np.ndarray, plane: str, context: tuple[int, ...]
    ) -> np.ndarray:
        if plane == "X-Y":
            return data[:, :, context[0]]
        if plane == "X-Z":
            return data[:, context[0], :]
        return data[context[0], :, :]

    def _editing_spacing(
        self, plane: str, image: Sequence4D
    ) -> tuple[float, float]:
        if plane in PLANE_AXES:
            h_axis, v_axis, _ = PLANE_AXES[plane]
            return image.spacing_xyz[h_axis], image.spacing_xyz[v_axis]
        spacing = image.spacing_xyz[TEMPORAL_AXES[plane]]
        return spacing, spacing

    def _view_for_plane(self, plane: str) -> SliceView | TemporalView:
        return self.temporal_view if plane in TEMPORAL_AXES else self.slice_views[plane]

    def _valid_plane_point(self, plane: str, h: int, v: int) -> bool:
        image = self.active_image
        if image is None:
            return False
        if plane in PLANE_AXES:
            h_axis, v_axis, _ = PLANE_AXES[plane]
            return 0 <= h < image.data.shape[h_axis] and 0 <= v < image.data.shape[v_axis]
        axis = TEMPORAL_AXES[plane]
        return 0 <= h < image.data.shape[axis] and 0 <= v < image.frame_count

    def _voxel_for_plane(self, plane: str, h: int, v: int) -> tuple[int, int, int, int]:
        x, y, z, t = self.cursor
        return {
            "X-Y": (h, v, z, t),
            "X-Z": (h, y, v, t),
            "Y-Z": (x, h, v, t),
            "X-T": (h, y, z, v),
            "Y-T": (x, h, z, v),
            "Z-T": (x, y, h, v),
        }[plane]

    def _view_hovered(self, plane: str, h: int, v: int, visible: bool) -> None:
        if visible:
            self._hover_status_context = (plane, h, v)
            self._refresh_cursor_status()
        elif self._hover_status_context is not None and self._hover_status_context[0] == plane:
            self._hover_status_context = None
            self.cursor_status.clear()
        if self._picker_held and visible:
            self._pick_label(plane, h, v, show_background=False)

    @staticmethod
    def _format_status_value(value: float) -> str:
        numeric = float(value)
        if np.isnan(numeric):
            return "NaN"
        if np.isposinf(numeric):
            return "Inf"
        if np.isneginf(numeric):
            return "-Inf"
        return f"{numeric:.5g}"

    def _refresh_cursor_status(self) -> None:
        context = self._hover_status_context
        image = self.active_image
        if context is None or image is None:
            self.cursor_status.clear()
            return
        plane, h, v = context
        if not self._valid_plane_point(plane, h, v):
            self.cursor_status.clear()
            return
        x, y, z, t = self._voxel_for_plane(plane, h, v)
        voxel = (x, y, z, t)
        physical = np.asarray(image.transform.origin_ras, dtype=float) + (
            image.transform.direction_ras
            @ (np.asarray((x, y, z), dtype=float) * np.asarray(image.spacing_xyz))
        )
        mask = self.active_mask
        label = int(mask.data[voxel]) if mask is not None else "-"
        self.cursor_status.setText(
            self._tr(
                "cursor_status",
                x=x + 1,
                y=y + 1,
                z=z + 1,
                t=t + 1,
                rx=self._format_status_value(physical[0]),
                ry=self._format_status_value(physical[1]),
                rz=self._format_status_value(physical[2]),
                intensity=self._format_status_value(image.data[voxel]),
                label=label,
            )
        )

    def _pick_label(
        self, plane: str, h: int, v: int, show_background: bool = True
    ) -> None:
        mask = self.active_mask
        if mask is None or not self._valid_plane_point(plane, h, v):
            return
        value = int(mask.data[self._voxel_for_plane(plane, h, v)])
        if value <= 0:
            if show_background:
                self.statusBar().showMessage(self._tr("picked_background"), 2500)
            return
        if value == self.active_label_value:
            return
        if value not in self.active_labels:
            self.active_labels[value] = default_label(value)
            self._sync_label_panel()
        self.active_label_value = value
        self.label_panel.select_label(value)

    def _apply_morphology(self) -> None:
        mask = self.active_mask
        if mask is None or not self.active_labels:
            return
        self._cancel_pending_contour(silent=True)
        self._clear_lasso_overlays()
        label_values = (
            tuple(sorted(self.active_labels))
            if self.morphology_panel.labels_scope.currentData() == "all"
            else (self.active_label_value,)
        )
        operation = str(self.morphology_panel.operation.currentData())
        component_scope = str(self.morphology_panel.component_scope.currentData())
        use_whole_sequence_4d = (
            operation == "remove_small_components" and component_scope == "whole_4d"
        )
        if use_whole_sequence_4d:
            frames = tuple(range(mask.frame_count))
        elif operation == "remove_small_components":
            frames = (
                tuple(range(mask.frame_count))
                if component_scope == "each_3d"
                else (self.cursor[3],)
            )
        else:
            frames = (
                tuple(range(mask.frame_count))
                if self.morphology_panel.frames_scope.currentData() == "all"
                else (self.cursor[3],)
            )
        before = capture_frames(mask, frames)
        progress_units = len(label_values) if use_whole_sequence_4d else len(frames) * len(label_values)
        progress = QProgressDialog(
            self._tr("morphology_running"),
            self._tr("cancel"),
            0,
            max(1, progress_units),
            self,
        )
        progress.setWindowTitle(self._tr("morphology_title"))
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress_units_done = 0

        def check_progress() -> bool:
            nonlocal progress_units_done
            progress_units_done += 1
            progress.setValue(min(progress_units_done, progress_units))
            QApplication.processEvents()
            return not progress.wasCanceled()

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if use_whole_sequence_4d:
                mask.data[...] = apply_label_morphology_4d(
                    mask.data,
                    label_values,
                    spacing_xyz=mask.spacing_xyz,
                    minimum_volume_mm3=self.morphology_panel.minimum_volume.value(),
                    progress=check_progress,
                )
            else:
                for frame_index, frame in enumerate(frames):
                    mask.data[..., frame] = apply_label_morphology(
                        mask.data[..., frame],
                        operation,
                        label_values,
                        spacing_xyz=mask.spacing_xyz,
                        minimum_volume_mm3=self.morphology_panel.minimum_volume.value(),
                        connectivity=int(self.morphology_panel.connectivity.currentData()),
                        radius_mm=self.morphology_panel.radius.value(),
                        progress=check_progress,
                    )
                    progress.setValue(
                        min((frame_index + 1) * len(label_values), progress_units)
                    )
                    QApplication.processEvents()
                    if progress.wasCanceled():
                        raise RuntimeError("Morphology cancelled")
            progress.setValue(progress_units)
        except Exception as error:
            restore_frames(mask, frames, before)
            if not progress.wasCanceled():
                QMessageBox.critical(self, self._tr("morphology_failed"), str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
            progress.close()

        command = build_edit_command(mask, frames, before, self.cursor[3])
        if command is None:
            self.statusBar().showMessage(self._tr("morphology_no_changes"), 3500)
            return
        mask.dirty = True
        self._undo_stack.append(command)
        self._undo_stack = self._undo_stack[-30:]
        self._redo_stack.clear()
        self._update_mask_combo_text()
        self.refresh_views()
        self._refresh_3d(dirty_values=command.changed_label_values())
        self._update_enabled_state()
        self.statusBar().showMessage(
            self._tr("morphology_applied", count=command.flat_indices.size), 5000
        )

    def _add_current_interpolation_keyframe(self) -> None:
        mask = self.active_mask
        if mask is None:
            return
        frame = int(np.clip(self.cursor[3], 0, mask.frame_count - 1))
        self.interpolation_panel.add_keyframe(frame)
        self.statusBar().showMessage(
            self._tr("interpolation_keyframe_added", frame=frame + 1), 2500
        )

    def _apply_interpolation(self) -> None:
        mask = self.active_mask
        if mask is None or not self.active_labels:
            return
        self._cancel_pending_contour(silent=True)
        self._clear_lasso_overlays()
        wrap = self.interpolation_panel.wrap_time.isChecked()
        explicit_keyframes = self.interpolation_panel.keyframe_values()
        timeline_keyframes = self.interpolation_panel.selected_frame_label_frames()
        # Keep the existing Add current frame list active; checked timeline
        # labels extend it so users can mix both workflows.
        selected_keyframes = tuple(sorted(set((*explicit_keyframes, *timeline_keyframes))))
        if selected_keyframes:
            if len(selected_keyframes) < 2:
                QMessageBox.information(
                    self,
                    self._tr("interpolation_dock"),
                    self._tr("interpolation_keyframe_error"),
                )
                return
            try:
                frames = keyframe_intermediate_frames(
                    selected_keyframes, mask.frame_count, wrap=wrap
                )
            except ValueError as error:
                QMessageBox.information(self, self._tr("interpolation_dock"), str(error))
                return
        else:
            start = self.interpolation_panel.start_frame.value() - 1
            end = self.interpolation_panel.end_frame.value() - 1
            frame_count = mask.frame_count
            if wrap:
                span = (end - start) % frame_count
                frames = tuple((start + offset) % frame_count for offset in range(1, span))
            else:
                frames = tuple(range(start + 1, end))
        if not frames:
            QMessageBox.information(
                self,
                self._tr("interpolation_dock"),
                self._tr("interpolation_frame_error"),
            )
            return
        label_values = (
            tuple(sorted(self.active_labels))
            if self.interpolation_panel.labels_scope.currentData() == "all"
            else (self.active_label_value,)
        )

        # The interpolation helpers report once for every selected label's
        # signed-distance preparation and once for every intermediate frame.
        # Keep the progress range in the same units for both the two-keyframe
        # and multi-keyframe paths so the dialog advances while the expensive
        # calculation is running rather than only when it has finished.
        if selected_keyframes:
            segments = list(zip(selected_keyframes, selected_keyframes[1:]))
            if wrap:
                segments.append((selected_keyframes[-1], selected_keyframes[0]))
            progress_units = 0
            for segment_start, segment_end in segments:
                span = (
                    (segment_end - segment_start) % mask.frame_count
                    if wrap
                    else segment_end - segment_start
                )
                if span >= 2:
                    progress_units += len(label_values) + span - 1
        else:
            progress_units = len(label_values) + len(frames)
        progress_units = max(1, int(progress_units))
        before = capture_frames(mask, frames)

        progress = QProgressDialog(
            self._tr("interpolation_running"),
            self._tr("cancel"),
            0,
            progress_units,
            self,
        )
        progress.setWindowTitle(self._tr("interpolation_title"))
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress_units_done = 0

        def check_progress() -> bool:
            nonlocal progress_units_done
            progress_units_done += 1
            progress.setValue(min(progress_units_done, progress_units))
            QApplication.processEvents()
            return not progress.wasCanceled()

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if selected_keyframes:
                interpolated = interpolate_label_keyframes(
                    mask.data,
                    selected_keyframes,
                    label_values,
                    spacing_xyz=mask.spacing_xyz,
                    wrap=wrap,
                    progress=check_progress,
                )
                if progress.wasCanceled():
                    raise RuntimeError("Label interpolation cancelled")
                for offset, frame in enumerate(frames):
                    mask.data[..., frame] = interpolated[..., frame]
                    QApplication.processEvents()
                    if progress.wasCanceled():
                        raise RuntimeError("Label interpolation cancelled")
            else:
                interpolated = interpolate_label_frames(
                    mask.data,
                    start,
                    end,
                    label_values,
                    spacing_xyz=mask.spacing_xyz,
                    wrap=wrap,
                    progress=check_progress,
                )
                if progress.wasCanceled():
                    raise RuntimeError("Label interpolation cancelled")
                if wrap:
                    for offset, frame in enumerate(frames):
                        mask.data[..., frame] = interpolated[..., offset]
                        QApplication.processEvents()
                        if progress.wasCanceled():
                            raise RuntimeError("Label interpolation cancelled")
                else:
                    mask.data[..., start + 1 : end] = interpolated
                    QApplication.processEvents()
                    if progress.wasCanceled():
                        raise RuntimeError("Label interpolation cancelled")
            progress.setValue(progress_units)
        except Exception as error:
            restore_frames(mask, frames, before)
            if not progress.wasCanceled():
                QMessageBox.critical(self, self._tr("interpolation_failed"), str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
            progress.close()

        command = build_edit_command(mask, frames, before, self.cursor[3])
        if command is None:
            self.statusBar().showMessage(self._tr("interpolation_no_changes"), 3500)
            return
        mask.dirty = True
        self._undo_stack.append(command)
        self._undo_stack = self._undo_stack[-30:]
        self._redo_stack.clear()
        self._update_mask_combo_text()
        self.refresh_views()
        self._refresh_3d(dirty_values=command.changed_label_values())
        self._update_enabled_state()
        self.statusBar().showMessage(
            self._tr("interpolation_applied", count=command.flat_indices.size), 5000
        )

    def undo(self) -> None:
        if not self._undo_stack:
            return
        self._cancel_pending_contour(silent=True)
        self._clear_lasso_overlays()
        command = self._undo_stack.pop()
        command.undo()
        self._redo_stack.append(command)
        if isinstance(command, EditCommand):
            self._show_command_mask(command)
            self._refresh_3d(dirty_values=command.changed_label_values())
        else:
            self._show_frame_label_command(command)

    def redo(self) -> None:
        if not self._redo_stack:
            return
        self._cancel_pending_contour(silent=True)
        self._clear_lasso_overlays()
        command = self._redo_stack.pop()
        command.redo()
        self._undo_stack.append(command)
        if isinstance(command, EditCommand):
            self._show_command_mask(command)
            self._refresh_3d(dirty_values=command.changed_label_values())
        else:
            self._show_frame_label_command(command)

    def _show_frame_label_command(self, command: FrameLabelEditCommand) -> None:
        """Reveal a frame-marker edit even when it targets another image."""
        image_index = next(
            (index for index, image in enumerate(self.images) if image is command.image),
            None,
        )
        if image_index is not None and self.active_image is not command.image:
            self.image_combo.setCurrentIndex(image_index)
        if self.active_image is command.image:
            self.cursor[3] = int(np.clip(command.frame, 0, command.image.frame_count - 1))
        if self.active_image is command.image:
            self._sync_frame_label_timeline(command.image)
            self.refresh_views()
            self._refresh_navigation_3d()
        self._update_enabled_state()

    def _show_command_mask(self, command: EditCommand) -> None:
        if self.active_image is None or not self.active_image.compatible_with(command.mask):
            matching_image = next(
                (
                    index
                    for index, image in enumerate(self.images)
                    if image.compatible_with(command.mask)
                ),
                None,
            )
            if matching_image is not None:
                self.image_combo.setCurrentIndex(matching_image)
        mask_index = next(
            index for index, mask in enumerate(self.masks) if mask is command.mask
        )
        self.mask_combo.setCurrentIndex(mask_index)
        self.cursor[3] = command.focus_frame
        for value in np.unique(command.mask.data.flat[command.flat_indices]):
            numeric = int(value)
            if numeric > 0 and numeric not in self._labels_for(command.mask):
                self._labels_for(command.mask)[numeric] = default_label(numeric)
        self._sync_label_panel()
        self._update_mask_combo_text()
        self.refresh_views()
        self._refresh_3d(dirty_values=command.changed_label_values())
        self._update_enabled_state()

    def _navigate_in_plane(self, plane: str, h: int, v: int) -> None:
        if not self._valid_plane_point(plane, h, v):
            return
        self.image_previews.set_plane(plane, emit=False)
        h_axis, v_axis, _ = PLANE_AXES[plane]
        self.cursor[h_axis], self.cursor[v_axis] = h, v
        self._clear_lasso_overlays()
        self.refresh_views()

    def _slice_view_activated(self, plane: str) -> None:
        if plane in PLANE_AXES:
            self._last_clicked_slice_plane = plane

    def _step_preferred_slice(self, delta: int) -> None:
        plane = self._last_clicked_slice_plane
        if plane not in PLANE_AXES:
            plane = (
                self._maximized_plane
                if self._maximized_plane in PLANE_AXES
                else "X-Y"
            )
        self._step_slice(plane, delta)

    def _step_slice(self, plane: str, delta: int) -> None:
        image = self.active_image
        if image is None:
            return
        fixed_axis = PLANE_AXES[plane][2]
        slice_count = int(image.data.shape[fixed_axis])
        if slice_count <= 0:
            return
        self.cursor[fixed_axis] = int(
            (self.cursor[fixed_axis] + int(delta)) % slice_count
        )
        self._clear_lasso_overlays()
        self.refresh_views()

    def _spatial_axis_requested(self, axis_name: str, index: int) -> None:
        image = self.active_image
        if image is None or axis_name not in AXIS_NAMES[:3]:
            return
        axis = AXIS_NAMES.index(axis_name)
        target = int(np.clip(index, 0, image.data.shape[axis] - 1))
        if target == self.cursor[axis]:
            return
        self.cursor[axis] = target
        self._clear_lasso_overlays()
        self.refresh_views()

    def _temporal_cursor_requested(self, mode: str, axis_index: int, time_index: int) -> None:
        image = self.active_image
        if image is None:
            return
        self.image_previews.set_plane(mode, emit=False)
        axis = TEMPORAL_AXES[mode]
        self.cursor[axis] = int(np.clip(axis_index, 0, image.data.shape[axis] - 1))
        self.cursor[3] = int(np.clip(time_index, 0, image.frame_count - 1))
        self._clear_lasso_overlays()
        self.refresh_views()
        self._refresh_navigation_3d()

    def _temporal_mode_changed(self, _index: int) -> None:
        if self._pending_contour is not None and self._pending_contour.plane in TEMPORAL_AXES:
            self._cancel_pending_contour(silent=True)
        if self._maximized_plane in TEMPORAL_AXES:
            self._maximized_plane = self.temporal_mode.currentText()
        self._clear_lasso_overlays()
        self.refresh_views()

    def _slider_axis_changed(self, _index: int = 0) -> None:
        image = self.active_image
        axis = int(self.slider_axis.currentData())
        maximum = image.data.shape[axis] - 1 if image is not None else 0
        self.frame_label_timeline.setVisible(image is not None and axis == 3)
        self.axis_slider.blockSignals(True)
        self.axis_slider.setRange(0, maximum)
        self.axis_slider.setValue(self.cursor[axis] if image is not None else 0)
        self.axis_slider.blockSignals(False)
        self._sync_slider()

    def _slider_value_changed(self, value: int) -> None:
        axis = int(self.slider_axis.currentData())
        old_time = self.cursor[3]
        self.cursor[axis] = value
        self._clear_lasso_overlays()
        self.refresh_views()
        if axis == 3 and value != old_time:
            self._refresh_navigation_3d()

    def _sync_slider(self) -> None:
        image = self.active_image
        axis = int(self.slider_axis.currentData())
        if image is None:
            self.slider_value_label.setText(f"{AXIS_NAMES[axis]} 0 / 0")
            return
        self.axis_slider.blockSignals(True)
        self.axis_slider.setValue(self.cursor[axis])
        self.axis_slider.blockSignals(False)
        self.slider_value_label.setText(
            f"{AXIS_NAMES[axis]} {self.cursor[axis] + 1} / {image.data.shape[axis]}"
        )

    def _clip_cursor(self) -> None:
        image = self.active_image
        if image is not None:
            for axis, size in enumerate(image.data.shape):
                self.cursor[axis] = int(np.clip(self.cursor[axis], 0, size - 1))

    def _tool_action_triggered(self, name: str, checked: bool) -> None:
        if name == "grow" and self.tool == "grow":
            fallback = self._tool_before_grow
            if fallback not in self.tool_actions or fallback == "grow":
                fallback = "brush"
            self.tool_actions[fallback].setChecked(True)
            self._set_tool(fallback)
            return
        if checked:
            self._set_tool(name)

    def _set_tool(self, name: str) -> None:
        previous = self.tool
        if self.tool != name:
            if self._stroke_tool == "grow" and self._stroke_mask is not None:
                self._clear_stroke()
            else:
                self._clear_grow_stroke_preview()
            self._cancel_pending_contour(silent=True)
            self._clear_lasso_overlays()
            self._clear_lasso_3d_state()
        if name == "grow" and previous != "grow":
            self._tool_before_grow = previous
        self.tool = name
        if name == "grow":
            self.grow_dock.show()
            self.grow_dock.raise_()
        elif previous == "grow":
            self.grow_dock.hide()
        if name == "lasso":
            self.lasso_dock.show()
            self.lasso_dock.raise_()
        elif previous == "lasso":
            self.lasso_dock.hide()
        self.viewer_3d.set_lasso_enabled(name == "lasso")
        self._brush_settings_changed()
        self.statusBar().showMessage(self._tr(f"tool_{name}"), 3500)

    def _set_picker_held(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self._picker_held == enabled:
            return
        self._picker_held = enabled
        self._brush_settings_changed()

    def _set_labels_hidden_held(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self._labels_hidden_held == enabled:
            return
        self._labels_hidden_held = enabled
        for view in [*self.slice_views.values(), self.temporal_view]:
            view.set_label_overlays_visible(not enabled)
        self.image_previews.set_label_overlays_visible(not enabled)
        self._refresh_streamline_overlays()

    def _brush_settings_changed(self, _value: object = None) -> None:
        if not hasattr(self, "brush_shape"):
            return
        shape = str(self.brush_shape.currentData())
        diameter = float(self.brush_diameter.value())
        effective_tool = "picker" if self._picker_held else self.tool
        for view in [*self.slice_views.values(), self.temporal_view]:
            view.set_editing_footprint(diameter, shape, effective_tool)

    def _adjust_brush_size(self, steps: int) -> None:
        self.brush_diameter.setValue(
            float(
                np.clip(
                    self.brush_diameter.value() + steps * self.brush_diameter.singleStep(),
                    self.brush_diameter.minimum(),
                    self.brush_diameter.maximum(),
                )
            )
        )

    def _edit_mode_toggled(self, mode: str, enabled: bool) -> None:
        if self._updating_edit_modes:
            return
        if enabled:
            self._updating_edit_modes = True
            try:
                for other_mode, toggle in self._edit_mode_toggles.items():
                    if other_mode != mode:
                        toggle.setChecked(False)
            finally:
                self._updating_edit_modes = False
        message_keys = {
            "all_frames": ("all_frames_on", "all_frames_off"),
            "threshold_bypass": ("threshold_bypass_on", "threshold_bypass_off"),
            "all_frames_bypass": (
                "all_frames_bypass_on",
                "all_frames_bypass_off",
            ),
            "all_frames_current_threshold": (
                "all_frames_current_threshold_on",
                "all_frames_current_threshold_off",
            ),
        }
        self.statusBar().showMessage(
            self._tr(message_keys[mode][0 if enabled else 1]), 4000
        )

    def _clear_edit_modes(self) -> None:
        self._updating_edit_modes = True
        try:
            for toggle in self._edit_mode_toggles.values():
                toggle.setChecked(False)
        finally:
            self._updating_edit_modes = False

    def _clear_edit_mode_holds(self) -> None:
        self._all_frames_held = False
        self._threshold_bypass_held = False
        self._all_frames_bypass_held = False
        self._all_frames_current_threshold_held = False
        self._edit_mode_shortcuts_used_for_stroke.clear()

    def _edit_mode_shortcut_is_held(self, shortcut_key: str) -> bool:
        attributes = {
            "all_frames_hold": "_all_frames_held",
            "threshold_bypass": "_threshold_bypass_held",
            "all_frames_bypass": "_all_frames_bypass_held",
            "all_frames_current_threshold": "_all_frames_current_threshold_held",
        }
        return bool(getattr(self, attributes[shortcut_key]))

    def _handle_edit_mode_shortcut(self, shortcut_key: str, pressed: bool) -> None:
        attributes = {
            "all_frames_hold": "_all_frames_held",
            "threshold_bypass": "_threshold_bypass_held",
            "all_frames_bypass": "_all_frames_bypass_held",
            "all_frames_current_threshold": "_all_frames_current_threshold_held",
        }
        modes = {
            "all_frames_hold": "all_frames",
            "threshold_bypass": "threshold_bypass",
            "all_frames_bypass": "all_frames_bypass",
            "all_frames_current_threshold": "all_frames_current_threshold",
        }
        if pressed:
            setattr(self, attributes[shortcut_key], True)
            self._edit_mode_shortcuts_used_for_stroke.discard(shortcut_key)
            if self._stroke_mask is not None:
                self._edit_mode_shortcuts_used_for_stroke.add(shortcut_key)
            return
        setattr(self, attributes[shortcut_key], False)
        if shortcut_key not in self._edit_mode_shortcuts_used_for_stroke:
            toggle = self._edit_mode_toggles[modes[shortcut_key]]
            toggle.setChecked(not toggle.isChecked())
        self._edit_mode_shortcuts_used_for_stroke.discard(shortcut_key)

    def _mark_held_edit_mode_shortcuts_used_for_stroke(self) -> None:
        if self._all_frames_held:
            self._edit_mode_shortcuts_used_for_stroke.add("all_frames_hold")
        if self._threshold_bypass_held:
            self._edit_mode_shortcuts_used_for_stroke.add("threshold_bypass")
        if self._all_frames_bypass_held:
            self._edit_mode_shortcuts_used_for_stroke.add("all_frames_bypass")
        if self._all_frames_current_threshold_held:
            self._edit_mode_shortcuts_used_for_stroke.add("all_frames_current_threshold")

    def _effective_edit_mode(self) -> str | None:
        # A held shortcut temporarily overrides the selected checkbox mode.
        for mode, held in (
            ("all_frames_bypass", self._all_frames_bypass_held),
            ("threshold_bypass", self._threshold_bypass_held),
            ("all_frames_current_threshold", self._all_frames_current_threshold_held),
            ("all_frames", self._all_frames_held),
        ):
            if held:
                return mode
        return next(
            (mode for mode, toggle in self._edit_mode_toggles.items() if toggle.isChecked()),
            None,
        )

    def _threshold_bypass_active(self) -> bool:
        return self._effective_edit_mode() in {"threshold_bypass", "all_frames_bypass"}

    def _all_frames_edit_active(self) -> bool:
        return self._effective_edit_mode() in {
            "all_frames", "all_frames_bypass", "all_frames_current_threshold"
        }

    def _update_mask_combo_text(self) -> None:
        for index, mask in enumerate(self.masks):
            self.mask_combo.setItemText(index, f"{mask.display_name}{' *' if mask.dirty else ''}")

    def _update_enabled_state(self) -> None:
        has_image = self.active_image is not None
        has_mask = self.active_mask is not None
        has_label = bool(self.active_labels)
        self.new_mask_action.setEnabled(has_image)
        self.close_all_action.setEnabled(bool(self.images or self.masks))
        self.save_action.setEnabled(has_mask)
        self.save_as_action.setEnabled(has_mask)
        self.copy_frame_action.setEnabled(has_mask)
        self.paste_frame_action.setEnabled(
            has_mask
            and self._copied_frame is not None
            and self._copied_frame_mask is self.active_mask
        )
        frame_count = self.active_mask.frame_count if has_mask else 0
        current_frame = int(self.cursor[3]) if has_mask else 0
        self.frame_scope_button.setEnabled(has_mask)
        self.copy_previous_frame_action.setEnabled(has_mask and current_frame > 0)
        self.copy_next_frame_action.setEnabled(
            has_mask and current_frame + 1 < frame_count
        )
        self.undo_action.setEnabled(bool(self._undo_stack))
        self.redo_action.setEnabled(bool(self._redo_stack))
        self.label_panel.setEnabled(has_mask or self.streamline_panel.enabled.isChecked())
        self.label_panel.add_button.setEnabled(has_mask)
        self.all_frames_toggle.setEnabled(has_mask)
        self.threshold_bypass_toggle.setEnabled(has_mask)
        self.all_frames_bypass_toggle.setEnabled(has_mask)
        self.all_frames_current_threshold_toggle.setEnabled(has_mask)
        self.frame_label_timeline.setEnabled(has_image)
        self.threshold_panel.setEnabled(has_image)
        self.threshold_panel.apply_button.setEnabled(has_image and has_mask)
        self.threshold_mask_action.setEnabled(has_image)
        self.grow_panel.setEnabled(has_image and has_mask)
        self.lasso_panel.setEnabled(has_mask and has_label)
        self.morphology_panel.setEnabled(has_mask and has_label)
        self.morphology_action.setEnabled(has_mask and has_label)
        self.interpolation_panel.setEnabled(
            has_mask and has_label and self.active_mask.frame_count >= 3
        )
        self.interpolation_action.setEnabled(
            has_mask and has_label and self.active_mask.frame_count >= 3
        )
        self.window_level_panel.setEnabled(has_image)
        self.display_action.setEnabled(has_image)
        for action in self.tool_actions.values():
            action.setEnabled(has_mask and has_label)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        if not self._confirm_unsaved_masks():
            event.ignore()
            return
        self._streamline_timer.stop()
        self.streamlines.shutdown()
        self.viewer_3d.close()
        event.accept()
