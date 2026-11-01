import os

os.environ.setdefault("QT_QPA_PLATFORM", "minimal")

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from spatiotemporal_labeler.io import AxisTransform, Sequence4D
from spatiotemporal_labeler.model import default_label
from spatiotemporal_labeler.ui import MainWindow
from spatiotemporal_labeler.ui.frame_labels import FrameLabel
from spatiotemporal_labeler.ui.label_panel import THRESHOLD_MASK_ITEM
from spatiotemporal_labeler.ui.region_grow_panel import RegionGrowPanel
from spatiotemporal_labeler.ui.threshold_panel import ThresholdPanel
from spatiotemporal_labeler.ui.viewer_3d import Mask3DViewer
from spatiotemporal_labeler.ui import viewer_3d as viewer_3d_module


def ensure_application():
    application = QApplication.instance() or QApplication([])
    application.setQuitOnLastWindowClosed(False)
    application.setOrganizationName("SpatioTemporalLabelerTests")
    application.setApplicationName("SpatioTemporalLabelerTests")
    return application


def make_sequence(data, spacing_xyz=(1.0, 1.0, 1.0)):
    transform = AxisTransform(
        original_axis_for_canonical=(0, 1, 2, 3),
        flipped_canonical_axes=(False, False, False),
        spacing_xyz=spacing_xyz,
        origin_ras=(0.0, 0.0, 0.0),
        direction_ras=np.eye(3),
    )
    return Sequence4D(np.asarray(data), {}, transform)


def make_window(image_data, mask_data, spacing_xyz=(1.0, 1.0, 1.0)):
    ensure_application()
    window = MainWindow()
    image = make_sequence(image_data, spacing_xyz)
    mask = make_sequence(mask_data, spacing_xyz)
    window.images.append(image)
    window.image_combo.addItem("image")
    window.masks.append(mask)
    window._mask_labels[id(mask)] = {1: default_label(1), 2: default_label(2)}
    window.mask_combo.addItem("mask")
    return window, image, mask


def finish_window(window, mask):
    mask.dirty = False
    window.close()
    window.deleteLater()


def test_active_image_starts_on_the_strongest_signal_frame():
    image_data = np.zeros((5, 4, 3, 4), dtype=np.float32)
    image_data[..., 1] = 2.0
    image_data[..., 3] = -4.0
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )

    assert window.cursor == [2, 2, 1, 3]
    finish_window(window, mask)


def test_switching_images_preserves_ras_position_and_time_frame():
    image_data = np.zeros((8, 7, 6, 4), dtype=np.float32)
    window, first, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    second = make_sequence(np.zeros((10, 9, 8, 2), dtype=np.float32))
    second.transform = AxisTransform(
        original_axis_for_canonical=(0, 1, 2, 3),
        flipped_canonical_axes=(False, False, False),
        spacing_xyz=(0.5, 1.0, 2.0),
        origin_ras=(1.0, 2.0, 3.0),
        direction_ras=np.eye(3),
    )
    window.images.append(second)
    window.image_combo.addItem("second")
    window.cursor = [3, 2, 1, 3]
    world = np.asarray(first.transform.origin_ras) + np.asarray(first.transform.direction_ras) @ (
        np.asarray(window.cursor[:3]) * np.asarray(first.spacing_xyz)
    )
    window.image_combo.setCurrentIndex(1)
    expected = np.rint(
        (world - np.asarray(second.transform.origin_ras))
        / np.asarray(second.spacing_xyz)
    ).astype(int)
    expected = np.clip(expected, 0, np.asarray(second.data.shape[:3]) - 1)
    assert window.cursor[:3] == expected.tolist()
    assert window.cursor[3] == 1
    finish_window(window, mask)


def test_add_label_suggests_the_first_unused_positive_value(monkeypatch):
    image_data = np.ones((3, 3, 1, 1), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window._mask_labels[id(mask)] = {
        value: default_label(value) for value in (1, 2, 3, 4, 7, 8)
    }
    suggested_values = []

    def get_int(_parent, _title, _label, value, _minimum, _maximum):
        suggested_values.append(value)
        return value, True

    monkeypatch.setattr(
        "spatiotemporal_labeler.ui.main_window.QInputDialog.getInt", get_int
    )
    monkeypatch.setattr(
        "spatiotemporal_labeler.ui.main_window.QInputDialog.getText",
        lambda *_args, **_kwargs: ("Label 5", True),
    )

    window._add_label()

    assert suggested_values == [5]
    assert 5 in window.active_labels
    assert window.active_label_value == 5
    finish_window(window, mask)


def test_double_click_label_changes_color_and_refreshes_styles(monkeypatch):
    image_data = np.ones((3, 3, 1, 1), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window._sync_label_panel()
    item = window.label_panel.list_widget.item(0)
    requested = []
    overlay_refreshes = []
    style_refreshes = []
    monkeypatch.setattr(
        "spatiotemporal_labeler.ui.main_window.QColorDialog.getColor",
        lambda *_args, **_kwargs: QColor(12, 34, 56),
    )
    monkeypatch.setattr(
        window,
        "_refresh_label_overlays",
        lambda: overlay_refreshes.append(True),
    )
    monkeypatch.setattr(
        window.viewer_3d,
        "set_label_styles",
        lambda *_args, **_kwargs: style_refreshes.append(True),
    )
    window.label_panel.colorRequested.connect(requested.append)

    window.label_panel._color_requested(item)

    assert requested == [1]
    assert window.active_labels[1].color == (12, 34, 56)
    assert mask.dirty
    assert overlay_refreshes == [True]
    assert style_refreshes == [True]
    finish_window(window, mask)


def test_threshold_constrains_brush_and_bypass_ignores_it():
    image_data = np.zeros((7, 7, 1, 2), dtype=np.float32)
    image_data[3:, :, :, :] = 10.0
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.cursor = [3, 3, 0, 0]
    window.brush_diameter.setValue(1.0)
    window.threshold_panel.set_bounds(5.0, 10.0)
    window._apply_threshold_mask()

    window._stroke_started("X-Y", 3, 3)
    window._stroke_finished("X-Y", 3, 3)

    assert np.all(mask.data[image_data < 5.0] == 0)
    assert mask.data[3, 3, 0, 0] == 1

    window._threshold_bypass_held = True
    window._stroke_started("X-Y", 1, 3)
    window._stroke_finished("X-Y", 1, 3)

    assert mask.data[1, 3, 0, 0] == 1
    finish_window(window, mask)


def test_drawing_mode_toggles_select_the_requested_frame_and_threshold_scope():
    image_data = np.ones((5, 1, 1, 3), dtype=np.float32)
    window, image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    threshold = np.zeros(image_data.shape, dtype=bool)
    threshold[3, 0, 0, :] = True
    window._applied_threshold_mask = threshold
    window._applied_threshold_image = image
    window.cursor = [0, 0, 0, 1]
    window.brush_diameter.setValue(1.0)

    window.all_frames_toggle.setChecked(True)
    window._stroke_started("X-Y", 3, 0)
    window._stroke_finished("X-Y", 3, 0)

    assert np.all(mask.data[3, 0, 0, :] == 1)
    assert not window.threshold_bypass_toggle.isChecked()
    assert not window.all_frames_bypass_toggle.isChecked()

    window.threshold_bypass_toggle.setChecked(True)
    window._stroke_started("X-Y", 1, 0)
    window._stroke_finished("X-Y", 1, 0)

    assert not window.all_frames_toggle.isChecked()
    assert not window.all_frames_bypass_toggle.isChecked()
    assert mask.data[1, 0, 0, 1] == 1
    assert not np.any(mask.data[1, 0, 0, (0, 2)])

    window.all_frames_bypass_toggle.setChecked(True)
    window._stroke_started("X-Y", 2, 0)
    window._stroke_finished("X-Y", 2, 0)

    assert not window.all_frames_toggle.isChecked()
    assert not window.threshold_bypass_toggle.isChecked()
    assert np.all(mask.data[2, 0, 0, :] == 1)
    finish_window(window, mask)


def test_drawing_mode_shortcuts_toggle_or_apply_only_to_a_held_stroke():
    image_data = np.ones((5, 1, 1, 3), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.shortcuts.update(
        {
            "all_frames_hold": "CapsLock",
            "threshold_bypass": "Q",
            "all_frames_bypass": "W",
        }
    )
    window.isActiveWindow = lambda: True
    window.cursor = [0, 0, 0, 1]
    window.brush_diameter.setValue(1.0)

    q_press = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_Q, Qt.KeyboardModifier.NoModifier
    )
    q_release = QKeyEvent(
        QEvent.Type.KeyRelease, Qt.Key.Key_Q, Qt.KeyboardModifier.NoModifier
    )
    assert window.eventFilter(window, q_press)
    assert window._threshold_bypass_held
    assert window.eventFilter(window, q_release)
    assert window.threshold_bypass_toggle.isChecked()

    w_press = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_W, Qt.KeyboardModifier.NoModifier
    )
    w_release = QKeyEvent(
        QEvent.Type.KeyRelease, Qt.Key.Key_W, Qt.KeyboardModifier.NoModifier
    )
    assert window.eventFilter(window, w_press)
    assert window.eventFilter(window, w_release)
    assert window.all_frames_bypass_toggle.isChecked()
    assert not window.threshold_bypass_toggle.isChecked()

    window._clear_edit_modes()
    caps_press = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_CapsLock, Qt.KeyboardModifier.NoModifier
    )
    caps_release = QKeyEvent(
        QEvent.Type.KeyRelease, Qt.Key.Key_CapsLock, Qt.KeyboardModifier.NoModifier
    )
    assert window.eventFilter(window, caps_press)
    window._stroke_started("X-Y", 4, 0)
    window._stroke_finished("X-Y", 4, 0)
    assert window.eventFilter(window, caps_release)

    assert not window.all_frames_toggle.isChecked()
    assert np.all(mask.data[4, 0, 0, :] == 1)
    finish_window(window, mask)


def test_copy_paste_frame_labels_is_undoable_and_uses_configurable_shortcuts():
    image_data = np.ones((3, 3, 1, 3), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[0, 0, 0, 0] = 1
    mask_data[1, 1, 0, 0] = 2
    mask_data[2, 2, 0, 1] = 1
    window, _image, mask = make_window(image_data, mask_data)
    window._set_frame_copy_scope("all")
    window.shortcuts.update({"copy_frame": "Ctrl+C", "paste_frame": "Ctrl+V"})
    window._apply_shortcuts()
    window.isActiveWindow = lambda: True
    window.cursor[3] = 0

    copy_event = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier
    )
    assert window.eventFilter(window, copy_event)
    assert window.copy_frame_action.shortcut().toString() == "Ctrl+C"

    window.cursor[3] = 1
    paste_event = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier
    )
    assert window.eventFilter(window, paste_event)
    assert np.array_equal(mask.data[..., 1], mask.data[..., 0])
    assert len(window._undo_stack) == 1

    window.undo()
    assert mask.data[2, 2, 0, 1] == 1
    window.redo()
    assert np.array_equal(mask.data[..., 1], mask.data[..., 0])
    finish_window(window, mask)


def test_active_label_frame_copy_preserves_other_labels_and_conflicts():
    image_data = np.ones((3, 3, 1, 2), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[0, 0, 0, 0] = 1
    mask_data[0, 1, 0, 0] = 1
    mask_data[1, 1, 0, 0] = 2
    mask_data[2, 2, 0, 1] = 1
    mask_data[0, 0, 0, 1] = 2
    window, _image, mask = make_window(image_data, mask_data)
    window.active_label_value = 1
    window._set_frame_copy_scope("active")
    window.cursor[3] = 0
    window._copy_current_frame()
    window.cursor[3] = 1
    window._paste_copied_frame()

    assert mask.data[2, 2, 0, 1] == 0
    assert mask.data[0, 1, 0, 1] == 1
    assert mask.data[0, 0, 0, 1] == 2
    assert mask.data[1, 1, 0, 1] == 0
    assert len(window._undo_stack) == 1
    window.undo()
    assert mask.data[2, 2, 0, 1] == 1
    assert mask.data[0, 0, 0, 1] == 2
    finish_window(window, mask)


def test_adjacent_frame_shortcuts_copy_into_current_frame():
    image_data = np.ones((2, 2, 1, 3), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[0, 0, 0, 0] = 1
    mask_data[1, 1, 0, 2] = 2
    window, _image, mask = make_window(image_data, mask_data)
    window._set_frame_copy_scope("all")
    window.shortcuts.update(
        {
            "copy_previous_frame": "Ctrl+Shift+Left",
            "copy_next_frame": "Ctrl+Shift+Right",
        }
    )
    window._apply_shortcuts()
    window.isActiveWindow = lambda: True
    window.cursor[3] = 1
    previous_event = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_Left,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    )
    assert window.eventFilter(window, previous_event)
    assert np.array_equal(mask.data[..., 1], mask.data[..., 0])

    next_event = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_Right,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    )
    assert window.eventFilter(window, next_event)
    assert np.array_equal(mask.data[..., 1], mask.data[..., 2])
    assert len(window._undo_stack) == 2
    finish_window(window, mask)


def test_pasting_identical_frame_does_not_create_history_entry():
    image_data = np.ones((2, 2, 1, 2), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[0, 0, 0, :] = 1
    window, _image, mask = make_window(image_data, mask_data)
    window._set_frame_copy_scope("all")
    window._copy_current_frame()
    window.cursor[3] = 1
    window._paste_copied_frame()
    assert not window._undo_stack
    finish_window(window, mask)


def test_keyframe_interpolation_updates_only_intermediate_frames_and_is_undoable():
    image_data = np.ones((9, 9, 3, 3), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[1:4, 3:6, 1, 0] = 1
    mask_data[3:6, 3:6, 1, 2] = 1
    mask_data[4, 4, 1, 1] = 2
    window, _image, mask = make_window(image_data, mask_data)
    window.active_label_value = 1
    original = mask.data.copy()
    window.interpolation_panel.set_frame_count(mask.frame_count, 0)
    window.interpolation_panel.start_frame.setValue(1)
    window.interpolation_panel.end_frame.setValue(3)
    window.interpolation_panel.labels_scope.setCurrentIndex(
        window.interpolation_panel.labels_scope.findData("selected")
    )

    window._apply_interpolation()

    assert np.array_equal(mask.data[..., 0], original[..., 0])
    assert np.array_equal(mask.data[..., 2], original[..., 2])
    assert mask.data[4, 4, 1, 1] == 2
    assert np.count_nonzero(mask.data[..., 1] == 1) > 0
    assert not np.array_equal(mask.data[..., 1], original[..., 1])
    assert len(window._undo_stack) == 1

    window.undo()
    assert np.array_equal(mask.data, original)
    window.redo()
    assert mask.data[4, 4, 1, 1] == 2
    assert np.count_nonzero(mask.data[..., 1] == 1) > 0
    finish_window(window, mask)


def test_time_navigation_wraps_and_handles_held_right_on_the_bottom_slider():
    image_data = np.ones((2, 2, 1, 3), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    window, _image, mask = make_window(image_data, mask_data)
    window.isActiveWindow = lambda: True
    window.cursor[3] = 2

    window._step_time(1)
    assert window.cursor[3] == 0
    window._step_time(-1)
    assert window.cursor[3] == 2

    window.cursor[3] = 2
    window.slider_axis.setCurrentIndex(0)
    repeated_right = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_Right,
        Qt.KeyboardModifier.NoModifier,
        "",
        True,
    )
    assert window.eventFilter(window.axis_slider, repeated_right)
    assert window.cursor[3] == 0
    assert window.axis_slider.value() == 0
    finish_window(window, mask)


def test_slice_navigation_wraps_and_handles_held_up_down():
    image_data = np.ones((2, 3, 2, 1), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    window, _image, mask = make_window(image_data, mask_data)
    window.isActiveWindow = lambda: True
    window.refresh_views = lambda: None
    window.cursor[:3] = [0, 0, 0]
    window.slice_views["X-Y"].viewActivated.emit("X-Y")

    repeated_down = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_Down,
        Qt.KeyboardModifier.NoModifier,
        "",
        True,
    )
    assert window.eventFilter(window, repeated_down)
    assert window.cursor[2] == 1

    repeated_down_again = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_Down,
        Qt.KeyboardModifier.NoModifier,
        "",
        True,
    )
    assert window.eventFilter(window, repeated_down_again)
    assert window.cursor[2] == 0

    window._step_slice("X-Y", -1)
    assert window.cursor[2] == 1
    finish_window(window, mask)


def test_cyclic_interpolation_panel_writes_wrapped_intermediate_frames():
    image_data = np.ones((7, 7, 1, 5), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[1:3, 2:5, 0, 3] = 1
    mask_data[1:3, 2:5, 0, 1] = 1
    window, _image, mask = make_window(image_data, mask_data)
    window.active_label_value = 1
    original = mask.data.copy()
    panel = window.interpolation_panel
    panel.set_frame_count(mask.frame_count, 0)
    assert panel.wrap_time.isChecked()
    panel.start_frame.setValue(4)
    panel.end_frame.setValue(2)
    panel.wrap_time.setChecked(True)

    window._apply_interpolation()

    assert np.array_equal(mask.data[..., 3], original[..., 3])
    assert np.array_equal(mask.data[..., 1], original[..., 1])
    assert np.count_nonzero(mask.data[..., 4] == 1) > 0
    assert np.count_nonzero(mask.data[..., 0] == 1) > 0
    assert len(window._undo_stack) == 1
    window.undo()
    assert np.array_equal(mask.data, original)
    finish_window(window, mask)


def test_cardiac_phase_markers_are_cached_on_load_and_shown_in_temporal_view():
    signal = [1.0, 1.0, 1.0, 2.0, 5.0, 8.0, 5.0, 2.0, 1.0, 1.0, 1.0, 1.0]
    image_data = np.zeros((4, 4, 1, len(signal)), dtype=np.float32)
    for frame, value in enumerate(signal):
        image_data[..., frame] = value
    window, image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.refresh_views()

    phases = window._cardiac_phases[id(image)]
    assert phases is not None
    assert phases.peak == 5
    assert window.interpolation_panel.phase_hint.text().startswith(
        ("检测相位", "Detected phases")
    )
    assert all(line.isVisible() for line in window.temporal_view.phase_lines.values())
    finish_window(window, mask)


def test_multiple_user_keyframes_interpolate_all_non_keyframes_as_one_edit():
    image_data = np.ones((7, 7, 1, 6), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    for frame in (0, 2, 4):
        mask_data[3:5, 3:6, 0, frame] = 1
    window, _image, mask = make_window(image_data, mask_data)
    original = mask.data.copy()
    panel = window.interpolation_panel
    panel.set_frame_count(mask.frame_count, 0)
    for frame in (0, 2, 4):
        panel.add_keyframe(frame)

    window._apply_interpolation()

    assert panel.keyframe_values() == (0, 2, 4)
    for frame in (0, 2, 4):
        assert np.array_equal(mask.data[..., frame], original[..., frame])
    for frame in (1, 3, 5):
        assert np.count_nonzero(mask.data[..., frame] == 1) > 0
    assert len(window._undo_stack) == 1
    window.undo()
    assert np.array_equal(mask.data, original)
    finish_window(window, mask)


def test_timeline_frame_labels_support_auto_manual_click_and_color_edit(monkeypatch):
    signal = [1.0, 1.0, 1.0, 2.0, 5.0, 8.0, 5.0, 2.0, 1.0, 1.0, 1.0, 1.0]
    image_data = np.zeros((4, 4, 1, len(signal)), dtype=np.float32)
    for frame, value in enumerate(signal):
        image_data[..., frame] = value
    window, image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.refresh_views()

    labels = window._frame_labels[id(image)]
    assert {label.phase_key for label in labels.values()} == {
        "systole_start",
        "peak",
        "diastole_start",
    }
    window.cursor[3] = 2
    monkeypatch.setattr(
        "spatiotemporal_labeler.ui.main_window.QInputDialog.getText",
        lambda *_args, **_kwargs: ("Custom phase", True),
    )
    window._add_frame_label()
    assert labels[2].name == "Custom phase"
    assert labels[2].phase_key is None

    window._frame_label_clicked(7)
    assert window.cursor[3] == 7

    monkeypatch.setattr(
        "spatiotemporal_labeler.ui.main_window.QColorDialog.getColor",
        lambda *_args, **_kwargs: QColor(12, 34, 56),
    )
    window._frame_label_context_requested(2, None)
    assert labels[2].color == "#0c2238"
    finish_window(window, mask)


def test_timeline_frame_labels_can_be_selected_for_interpolation():
    image_data = np.ones((5, 5, 1, 5), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[1:3, 1:3, 0, 0] = 1
    mask_data[2:4, 2:4, 0, 4] = 1
    window, image, mask = make_window(image_data, mask_data)
    window._frame_labels[id(image)] = {
        0: window._frame_labels[id(image)].get(0)
        or FrameLabel(0, "Start", "#4f8cc9"),
        4: FrameLabel(4, "End", "#4f8cc9"),
    }
    window._sync_frame_label_timeline(image)
    panel = window.interpolation_panel
    assert panel.selected_frame_label_frames() == (0, 4)
    panel.frame_labels_list.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert panel.selected_frame_label_frames() == (0,)
    finish_window(window, mask)


def test_lasso_respects_the_selected_threshold_bypass_mode():
    image_data = np.ones((5, 5, 1, 1), dtype=np.float32)
    mask_data = np.ones(image_data.shape, dtype=np.uint8)
    window, image, mask = make_window(image_data, mask_data)
    threshold = np.zeros(image_data.shape, dtype=bool)
    threshold[2, 2, 0, 0] = True
    window._applied_threshold_mask = threshold
    window._applied_threshold_image = image
    window._set_tool("lasso")

    window._stroke_started("X-Y", 1, 1)
    window._stroke_moved("X-Y", 3, 1)
    window._stroke_moved("X-Y", 3, 3)
    window._stroke_finished("X-Y", 1, 3)

    assert mask.data[2, 2, 0, 0] == 0
    assert mask.data[1, 1, 0, 0] == 1
    window.undo()

    window.threshold_bypass_toggle.setChecked(True)
    window._stroke_started("X-Y", 1, 1)
    window._stroke_moved("X-Y", 3, 1)
    window._stroke_moved("X-Y", 3, 3)
    window._stroke_finished("X-Y", 1, 3)

    assert mask.data[1, 1, 0, 0] == 0
    finish_window(window, mask)


def test_3d_lasso_respects_the_selected_threshold_bypass_mode():
    image_data = np.ones((3, 3, 1, 1), dtype=np.float32)
    mask_data = np.ones(image_data.shape, dtype=np.uint8)
    window, image, mask = make_window(image_data, mask_data)
    threshold = np.zeros(image_data.shape, dtype=bool)
    threshold[1, 1, 0, 0] = True
    window._applied_threshold_mask = threshold
    window._applied_threshold_image = image
    window.viewer_3d.lasso_voxel_mask = lambda *args, **kwargs: np.ones(
        mask.data.shape[:3], dtype=bool
    )
    window._set_tool("lasso")

    window._lasso_3d_started()
    window._lasso_3d_finished([])

    assert mask.data[1, 1, 0, 0] == 0
    assert mask.data[0, 0, 0, 0] == 1
    window.undo()

    window.threshold_bypass_toggle.setChecked(True)
    window._lasso_3d_started()
    window._lasso_3d_finished([])

    assert not np.any(mask.data)
    finish_window(window, mask)


def test_eraser_only_clears_the_active_label_across_all_time_frames():
    image_data = np.ones((7, 7, 1, 2), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[3, 3, 0, :] = 1
    mask_data[4, 3, 0, :] = 2
    window, _image, mask = make_window(image_data, mask_data)
    original = mask.data.copy()
    window.active_label_value = 1
    window.brush_shape.setCurrentIndex(window.brush_shape.findData("square"))
    window.brush_diameter.setValue(3.0)
    window.all_frames_toggle.setChecked(True)
    window._set_tool("eraser")

    window._stroke_started("X-Y", 3, 3)
    window._stroke_finished("X-Y", 3, 3)

    assert np.all(mask.data[3, 3, 0, :] == 0)
    assert np.all(mask.data[4, 3, 0, :] == 2)
    assert len(window._undo_stack) == 1
    window.undo()
    assert np.array_equal(mask.data, original)
    finish_window(window, mask)


def test_temporary_eraser_only_clears_the_active_label_in_a_temporal_view():
    image_data = np.ones((7, 7, 1, 3), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[3, 3, 0, :] = 1
    mask_data[4, 3, 0, 1] = 2
    window, _image, mask = make_window(image_data, mask_data)
    window.cursor = [3, 3, 0, 1]
    window.active_label_value = 1
    window.brush_shape.setCurrentIndex(window.brush_shape.findData("square"))
    window.brush_diameter.setValue(3.0)

    window._stroke_started("X-T", 3, 1, temporary_erase=True)
    window._stroke_finished("X-T", 3, 1, _temporary_erase=True)

    assert mask.data[3, 3, 0, 1] == 0
    assert mask.data[4, 3, 0, 1] == 2
    assert window.tool == "brush"
    finish_window(window, mask)


def test_threshold_apply_creates_one_toggleable_replaceable_special_label():
    image_data = np.zeros((7, 7, 1, 2), dtype=np.float32)
    image_data[3:, :, :, :] = 10.0
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.threshold_panel.set_bounds(5.0, 10.0)

    window._apply_threshold_mask()

    first = window._applied_threshold_mask.copy()
    threshold_items = [
        window.label_panel.list_widget.item(row)
        for row in range(window.label_panel.list_widget.count())
        if window.label_panel.list_widget.item(row).data(Qt.ItemDataRole.UserRole)
        == THRESHOLD_MASK_ITEM
    ]
    assert len(threshold_items) == 1
    assert window._active_threshold_selection() is not None

    window.threshold_panel.set_bounds(0.0, 0.0)
    window._apply_threshold_mask()

    assert not np.array_equal(window._applied_threshold_mask, first)
    assert sum(
        window.label_panel.list_widget.item(row).data(Qt.ItemDataRole.UserRole)
        == THRESHOLD_MASK_ITEM
        for row in range(window.label_panel.list_widget.count())
    ) == 1
    threshold_item = next(
        window.label_panel.list_widget.item(row)
        for row in range(window.label_panel.list_widget.count())
        if window.label_panel.list_widget.item(row).data(Qt.ItemDataRole.UserRole)
        == THRESHOLD_MASK_ITEM
    )
    threshold_item.setCheckState(Qt.CheckState.Unchecked)
    assert window._active_threshold_selection() is None
    window.label_panel.list_widget.setCurrentItem(threshold_item)
    window.label_panel._delete_requested()
    assert window._applied_threshold_mask is None
    finish_window(window, mask)


def test_threshold_context_menu_creates_a_saved_all_frame_label_with_sparse_undo(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QMenu
    from spatiotemporal_labeler.model import labels_from_sequence

    def fail_dialog(_parent, title, message):
        raise AssertionError(f"{title}: {message}")

    monkeypatch.setattr(QMessageBox, "critical", fail_dialog)

    image_data = np.zeros((5, 4, 2, 3), dtype=np.float32)
    image_data[1:3, :, :, 0] = 10
    image_data[2:4, :, :, 1] = 10
    image_data[3:5, :, :, 2] = 10
    initial = np.zeros(image_data.shape, dtype=np.int16)
    initial[1, 0, 0, 0] = 1
    initial[2, 1, 0, 1] = 7
    window, _image, mask = make_window(image_data, initial.copy())
    window._mask_labels[id(mask)] = {value: default_label(value) for value in (1, 2, 7)}
    window.threshold_panel.set_bounds(5, 10)
    window._apply_threshold_mask()
    applied = window._applied_threshold_mask.copy()
    # The applied snapshot is independent of the live candidate and checkbox.
    window.threshold_panel.set_bounds(0, 0)
    window._threshold_visibility_changed(False)
    window.threshold_bypass_toggle.setChecked(True)
    window._sync_label_panel()
    window.label_panel.list_widget.doItemsLayout()
    item = next(window.label_panel.list_widget.item(row)
                for row in range(window.label_panel.list_widget.count())
                if window.label_panel.list_widget.item(row).data(Qt.ItemDataRole.UserRole)
                == THRESHOLD_MASK_ITEM)
    position = window.label_panel.list_widget.visualItemRect(item).center()
    triggered = []

    errors = []

    def choose_create():
        menu = window.label_panel.findChildren(QMenu)[-1]
        try:
            action = next(action for action in menu.actions() if action.text() == "Create label")
            action.trigger()
            triggered.append(True)
        except Exception as error:
            errors.append(error)
        finally:
            menu.close()

    from PySide6.QtCore import QTimer
    QTimer.singleShot(0, choose_create)
    window.label_panel._show_label_menu(position)
    assert errors == []
    assert triggered == [True]
    expected = initial.copy()
    changed = applied & (initial == 0)
    expected[changed] = 3
    assert np.array_equal(mask.data, expected)
    assert mask.data.dtype == np.int16
    assert window.active_label_value == 3
    assert window.active_labels[3].name == "Label 3"
    assert mask.dirty
    assert len(window._undo_stack) == 1
    assert window._undo_stack[0].flat_indices.size == np.count_nonzero(changed)
    assert np.array_equal(window._applied_threshold_mask, applied)
    assert not window._applied_threshold_visible

    # Use the normal UI save path, including label metadata serialization.
    mask.path = tmp_path / "converted.seg.seq.nrrd"
    assert window.save_mask()
    loaded = Sequence4D.load(mask.path)
    assert np.array_equal(loaded.data, expected)
    assert loaded.data.dtype == np.int16
    assert labels_from_sequence(loaded)[3] == window.active_labels[3]

    window.undo()
    assert np.array_equal(mask.data, initial)
    assert 3 in window.active_labels  # Label definitions follow ordinary add-label behavior.
    window.redo()
    assert np.array_equal(mask.data, expected)
    assert np.array_equal(window._applied_threshold_mask, applied)
    finish_window(window, mask)


def test_threshold_label_conversion_is_a_noop_for_empty_or_fully_occupied_selection():
    image_data = np.ones((3, 3, 2, 2), dtype=np.float32)
    window, image, mask = make_window(image_data, np.zeros(image_data.shape, dtype=np.uint8))
    window._applied_threshold_image = image
    window._applied_threshold_mask = np.zeros(image_data.shape, dtype=bool)
    window._create_label_from_threshold()
    assert set(window.active_labels) == {1, 2}
    assert not window._undo_stack
    assert not mask.dirty

    mask.data[:] = 2
    window._applied_threshold_mask[:] = True
    window._create_label_from_threshold()
    assert np.all(mask.data == 2)
    assert set(window.active_labels) == {1, 2}
    assert not window._undo_stack
    assert not mask.dirty
    finish_window(window, mask)


def test_threshold_label_conversion_refuses_exhausted_dtype_without_overflow():
    image_data = np.ones((3, 3, 2, 2), dtype=np.float32)
    window, image, mask = make_window(image_data, np.zeros(image_data.shape, dtype=np.int8))
    window._mask_labels[id(mask)] = {value: default_label(value) for value in range(1, 128)}
    window._applied_threshold_image = image
    window._applied_threshold_mask = np.ones(image_data.shape, dtype=bool)
    window._create_label_from_threshold()
    assert not np.any(mask.data)
    assert len(window.active_labels) == 127
    assert not window._undo_stack
    assert not mask.dirty
    assert "No unused label values" in window.statusBar().currentMessage()
    finish_window(window, mask)


def test_threshold_label_conversion_requires_an_applied_snapshot_on_a_matching_grid():
    image_data = np.ones((3, 3, 2, 2), dtype=np.float32)
    window, image, mask = make_window(image_data, np.zeros(image_data.shape, dtype=np.uint8))
    window._create_label_from_threshold()  # Live candidate alone cannot be converted.
    assert not window._undo_stack
    window._apply_threshold_mask()
    # Same dimensions, different physical spacing: conversion must be rejected.
    window._applied_threshold_image = make_sequence(image_data, spacing_xyz=(2, 1, 1))
    window._create_label_from_threshold()
    assert not np.any(mask.data)
    assert set(window.active_labels) == {1, 2}
    assert not window._undo_stack
    assert not mask.dirty
    finish_window(window, mask)


def test_applied_threshold_survives_compatible_image_switch_until_replaced_or_deleted():
    image_data = np.zeros((7, 7, 1, 2), dtype=np.float32)
    image_data[3:, :, :, :] = 10.0
    window, image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.threshold_panel.set_bounds(5.0, 10.0)
    window._apply_threshold_mask()
    applied = window._applied_threshold_mask.copy()

    second = make_sequence(image_data + 20.0)
    window.images.append(second)
    window.image_combo.addItem("second image")
    window.image_combo.setCurrentIndex(1)

    assert np.array_equal(window._applied_threshold_mask, applied)
    assert window._active_threshold_selection() is not None
    assert window._applied_threshold_image is image

    window.image_combo.setCurrentIndex(0)
    window.threshold_panel.set_bounds(0.0, 0.0)
    window._apply_threshold_mask()
    assert not np.array_equal(window._applied_threshold_mask, applied)

    window._delete_threshold_mask()
    assert window._applied_threshold_mask is None
    finish_window(window, mask)


def test_applied_threshold_is_retained_but_inactive_on_an_incompatible_image():
    image_data = np.zeros((5, 5, 2, 1), dtype=np.float32)
    window, image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.threshold_panel.set_percent_bounds(0.0, 100.0)
    window._apply_threshold_mask()
    applied = window._applied_threshold_mask.copy()

    second = make_sequence(image_data)
    second.transform = AxisTransform(
        original_axis_for_canonical=(0, 1, 2, 3),
        flipped_canonical_axes=(False, False, False),
        spacing_xyz=(1.0, 1.0, 1.0),
        origin_ras=(2.0, 0.0, 0.0),
        direction_ras=np.eye(3),
    )
    window.images.append(second)
    window.image_combo.addItem("incompatible image")
    window.image_combo.setCurrentIndex(1)

    assert np.array_equal(window._applied_threshold_mask, applied)
    assert window._active_threshold_selection() is None

    window.image_combo.setCurrentIndex(0)
    assert window._active_threshold_selection() is not None
    finish_window(window, mask)


def test_temporal_propagation_stroke_keeps_labels_unchanged_until_release_and_honors_barriers():
    image_data = np.ones((7, 7, 1, 2), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[1, 1, 0, 1] = 2
    window, _image, mask = make_window(image_data, mask_data)
    window.cursor = [1, 2, 0, 0]
    window.brush_diameter.setValue(1.0)
    window.grow_panel.tolerance.setValue(0.0)
    window.grow_panel.max_displacement.setValue(0.0)
    window._set_tool("grow")
    original = mask.data.copy()

    window._stroke_started("X-Y", 1, 1)
    window._stroke_moved("X-Y", 2, 5)

    assert np.array_equal(mask.data, original)
    assert window._grow_stroke_seeds
    preview = window.slice_views["X-Y"].region_grow_preview_item.image
    assert preview is not None
    assert np.any(preview[..., 3] > 0)
    window._stroke_finished("X-Y", 2, 5)

    assert window.slice_views["X-Y"].region_grow_preview_item.image is None
    stroke_coordinates = ((1, 1), (1, 2), (2, 3), (2, 4), (2, 5))
    assert all(mask.data[x, y, 0, 0] == 1 for x, y in stroke_coordinates)
    assert all(mask.data[x, y, 0, 1] == 1 for x, y in stroke_coordinates[1:])
    assert mask.data[1, 1, 0, 1] == 2
    assert not np.any(mask.data[:1])
    assert not np.any(mask.data[3:])
    assert len(window._undo_stack) == 1
    window.undo()
    assert np.array_equal(mask.data, original)
    window.redo()
    assert all(mask.data[x, y, 0, 0] == 1 for x, y in stroke_coordinates)
    finish_window(window, mask)


def test_temporal_propagation_panel_and_spatial_stroke_footprints_cover_all_spatial_views():
    image_data = np.full((5, 5, 5, 1), np.nan, dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    window, _image, mask = make_window(image_data, mask_data)

    assert not hasattr(window.grow_panel, "scope")
    assert window.grow_panel.max_displacement.suffix() == " mm"
    assert window.grow_panel.all_frames.isChecked()
    assert not window.grow_panel.frames_each_side.isEnabled()
    assert not window.grow_panel.replace_other_labels.isChecked()
    assert window.grow_panel.inward_only.isChecked()

    window.grow_panel.tolerance.setValue(0.0)
    window.grow_panel.max_displacement.setValue(0.0)
    window.brush_diameter.setValue(3.0)
    window._set_tool("grow")
    window.cursor = [2, 2, 2, 0]
    image_data[1:4, 1:4, 2, 0] = 1.0

    window._stroke_started("X-Y", 2, 2)
    assert len(window._grow_stroke_seeds) == 9
    assert not np.any(mask.data)
    window._stroke_finished("X-Y", 2, 2)
    assert np.all(mask.data[1:4, 1:4, 2, 0] == 1)

    mask.data.fill(0)
    image_data.fill(np.nan)
    image_data[1, 2, 3, 0] = 1.0
    window.brush_diameter.setValue(1.0)
    window.cursor = [2, 2, 2, 0]
    window._stroke_started("X-Z", 1, 3)
    window._stroke_finished("X-Z", 1, 3)
    assert mask.data[1, 2, 3, 0] == 1

    mask.data.fill(0)
    image_data.fill(np.nan)
    image_data[2, 1, 3, 0] = 1.0
    window._stroke_started("Y-Z", 1, 3)
    window._stroke_finished("Y-Z", 1, 3)
    assert mask.data[2, 1, 3, 0] == 1
    finish_window(window, mask)


def test_temporal_propagation_uses_all_frames_by_default_and_can_replace_labels():
    image_data = np.ones((2, 1, 1, 3), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[1, 0, 0, 2] = 2
    window, _image, mask = make_window(image_data, mask_data)
    window.cursor = [1, 0, 0, 1]
    window.brush_diameter.setValue(1.0)
    window.grow_panel.tolerance.setValue(0.0)
    window.grow_panel.max_displacement.setValue(0.0)
    window.grow_panel.replace_other_labels.setChecked(False)
    window.all_frames_toggle.setChecked(True)
    window._set_tool("grow")

    window._stroke_started("X-Y", 1, 0)
    window._stroke_finished("X-Y", 1, 0)

    assert np.all(mask.data[1, 0, 0, :2] == 1)
    assert mask.data[1, 0, 0, 2] == 2
    assert not np.any(mask.data[0])

    window.undo()
    window.grow_panel.replace_other_labels.setChecked(True)
    window._stroke_started("X-Y", 1, 0)
    window._stroke_finished("X-Y", 1, 0)

    assert np.all(mask.data[1, 0, 0, :] == 1)
    assert window.statusBar().currentMessage() == window._tr(
        "grow_applied", added=2, replaced=1, sources="2: 1"
    )
    finish_window(window, mask)


def test_temporal_propagation_uses_the_configured_maximum_displacement():
    # 位移参数为零时不能平移；增大到一个体素后才接受相邻位置的目标。
    image_data = np.zeros((2, 1, 1, 2), dtype=np.float32)
    image_data[0, 0, 0, 0] = 10.0
    image_data[1, 0, 0, 1] = 10.0
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.cursor = [0, 0, 0, 0]
    window.brush_diameter.setValue(1.0)
    window.grow_panel.tolerance.setValue(0.0)
    window.grow_panel.max_displacement.setValue(0.0)
    window._set_tool("grow")

    window._stroke_started("X-Y", 0, 0)
    window._stroke_finished("X-Y", 0, 0)

    assert mask.data[0, 0, 0, 0] == 1
    assert mask.data[1, 0, 0, 1] == 0
    window.undo()
    window.grow_panel.max_displacement.setValue(1.0)
    # 此用例专门验证跨起笔足迹的位移，显式关闭新的默认保护。
    window.grow_panel.inward_only.setChecked(False)

    window._stroke_started("X-Y", 0, 0)
    window._stroke_finished("X-Y", 0, 0)

    assert mask.data[0, 0, 0, 0] == 1
    assert mask.data[1, 0, 0, 1] == 1
    finish_window(window, mask)


def test_temporal_propagation_inward_only_keeps_matches_inside_the_stroke_footprint():
    image_data = np.zeros((2, 1, 1, 2), dtype=np.float32)
    image_data[0, 0, 0, 0] = 10.0
    image_data[1, 0, 0, 1] = 10.0
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.cursor = [0, 0, 0, 0]
    window.brush_diameter.setValue(1.0)
    window.grow_panel.tolerance.setValue(0.0)
    window.grow_panel.max_displacement.setValue(1.0)
    window.grow_panel.inward_only.setChecked(True)
    window._set_tool("grow")

    window._stroke_started("X-Y", 0, 0)
    window._stroke_finished("X-Y", 0, 0)

    assert mask.data[0, 0, 0, 0] == 1
    assert mask.data[1, 0, 0, 1] == 0
    finish_window(window, mask)


def test_temporal_propagation_uses_the_configured_motion_smoothness():
    # 面板参数应使传播在贴邻同强度候选中保持已建立的运动轨迹。
    image_data = np.zeros((3, 1, 1, 3), dtype=np.float32)
    image_data[0, 0, 0, 0] = 100.0
    image_data[1, 0, 0, 1] = 100.0
    image_data[1, 0, 0, 2] = 100.0
    image_data[2, 0, 0, 2] = 100.0
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.cursor = [0, 0, 0, 0]
    window.brush_diameter.setValue(1.0)
    window.grow_panel.tolerance.setValue(0.0)
    window.grow_panel.max_displacement.setValue(1.0)
    window.grow_panel.motion_smoothness.setValue(0.0)
    # 此用例验证跨足迹运动的连续性，显式关闭新的默认保护。
    window.grow_panel.inward_only.setChecked(False)
    window._set_tool("grow")

    window._stroke_started("X-Y", 0, 0)
    window._stroke_finished("X-Y", 0, 0)

    assert mask.data[1, 0, 0, 2] == 1
    assert mask.data[2, 0, 0, 2] == 0
    window.undo()
    window.grow_panel.motion_smoothness.setValue(1.0)
    window.grow_panel.max_motion_change.setValue(0.1)

    window._stroke_started("X-Y", 0, 0)
    window._stroke_finished("X-Y", 0, 0)

    assert mask.data[1, 0, 0, 2] == 0
    assert mask.data[2, 0, 0, 2] == 1
    finish_window(window, mask)


def test_temporal_propagation_undo_and_redo_restore_every_affected_frame():
    image_data = np.ones((1, 1, 1, 3), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    window, _image, mask = make_window(image_data, mask_data)
    window.cursor = [0, 0, 0, 1]
    window.brush_diameter.setValue(1.0)
    window.grow_panel.tolerance.setValue(0.0)
    window.grow_panel.max_displacement.setValue(0.0)
    window._set_tool("grow")
    original = mask.data.copy()

    window._stroke_started("X-Y", 0, 0)
    window._stroke_finished("X-Y", 0, 0)
    grown = mask.data.copy()

    assert np.all(grown == 1)
    assert len(window._undo_stack) == 1
    assert window._undo_stack[-1].flat_indices.size == 3
    window.undo()
    assert np.array_equal(mask.data, original)
    window.redo()
    assert np.array_equal(mask.data, grown)
    finish_window(window, mask)


def test_temporal_propagation_threshold_bypass_is_captured_at_stroke_start_and_temporal_views_are_read_only():
    image_data = np.ones((5, 1, 1, 1), dtype=np.float32)
    window, image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    threshold = np.zeros(image_data.shape, dtype=bool)
    threshold[:2] = True
    window._applied_threshold_mask = threshold
    window._applied_threshold_image = image
    window.cursor = [0, 0, 0, 0]
    window.brush_diameter.setValue(1.0)
    window.grow_panel.tolerance.setValue(0.0)
    window.grow_panel.max_displacement.setValue(0.0)
    window._set_tool("grow")

    window._stroke_started("X-Y", 0, 0)
    window._stroke_finished("X-Y", 0, 0)

    assert mask.data[0, 0, 0, 0] == 1
    assert not np.any(mask.data[1:, 0, 0, 0])
    window.undo()
    window._threshold_bypass_held = True
    window._stroke_started("X-Y", 0, 0)
    window._threshold_bypass_held = False
    window._stroke_finished("X-Y", 0, 0)

    assert mask.data[0, 0, 0, 0] == 1
    before_temporal = mask.data.copy()
    window._stroke_started("X-T", 0, 0)
    window._stroke_finished("X-T", 0, 0)
    assert np.array_equal(mask.data, before_temporal)
    finish_window(window, mask)


def test_threshold_bypass_mode_keeps_temporal_propagation_range_in_the_grow_panel():
    image_data = np.ones((1, 1, 1, 5), dtype=np.float32)
    window, image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    threshold = np.zeros(image_data.shape, dtype=bool)
    threshold[..., 2] = True
    window._applied_threshold_mask = threshold
    window._applied_threshold_image = image
    window.cursor = [0, 0, 0, 2]
    window.brush_diameter.setValue(1.0)
    window.grow_panel.tolerance.setValue(0.0)
    window.grow_panel.max_displacement.setValue(0.0)
    window.grow_panel.all_frames.setChecked(False)
    window.grow_panel.frames_each_side.setValue(1)
    window.threshold_bypass_toggle.setChecked(True)
    window._set_tool("grow")

    window._stroke_started("X-Y", 0, 0)
    window._stroke_finished("X-Y", 0, 0)

    assert np.array_equal(mask.data[0, 0, 0, :], [0, 1, 1, 1, 0])
    finish_window(window, mask)


def test_region_grow_preview_and_seeds_are_filtered_by_threshold_before_release():
    image_data = np.ones((5, 5, 1, 1), dtype=np.float32)
    window, image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    threshold = np.zeros(image_data.shape, dtype=bool)
    threshold[2, 2, 0, 0] = True
    window._applied_threshold_mask = threshold
    window._applied_threshold_image = image
    window.cursor = [2, 2, 0, 0]
    window.brush_diameter.setValue(3.0)
    window.grow_panel.tolerance.setValue(0.0)
    window.grow_panel.max_displacement.setValue(0.0)
    window._set_tool("grow")

    window._stroke_started("X-Y", 2, 2)

    assert window._grow_stroke_seeds == {(2, 2, 0, 0)}
    preview = window.slice_views["X-Y"].region_grow_preview_item.image
    assert preview is not None
    assert np.count_nonzero(preview[..., 3]) == 1
    assert not np.any(mask.data)
    window._stroke_finished("X-Y", 2, 2)
    assert mask.data[2, 2, 0, 0] == 1

    window._threshold_bypass_held = True
    window._stroke_started("X-Y", 2, 2)
    window._threshold_bypass_held = False

    assert len(window._grow_stroke_seeds) > 1
    window._clear_stroke()
    finish_window(window, mask)


def test_2d_lasso_erase_respects_all_time_frames_and_is_one_undo():
    image_data = np.ones((9, 9, 1, 3), dtype=np.float32)
    mask_data = np.ones(image_data.shape, dtype=np.uint8)
    window, _image, mask = make_window(image_data, mask_data)
    original = mask.data.copy()
    window._set_tool("lasso")
    window.all_frames_toggle.setChecked(True)

    window._stroke_started("X-Y", 2, 2)
    window._stroke_moved("X-Y", 6, 2)
    window._stroke_moved("X-Y", 6, 6)
    window._stroke_finished("X-Y", 2, 6)

    assert np.all(mask.data[4, 4, 0, :] == 0)
    assert np.all(mask.data[1, 1, 0, :] == 1)
    assert window.slice_views["X-Y"].lasso_overlay.path.xData is None
    assert len(window.slice_views["X-Y"].lasso_overlay.fill.polygon()) == 0
    assert len(window._undo_stack) == 1
    window.undo()
    assert np.array_equal(mask.data, original)
    finish_window(window, mask)


def test_contour_fill_respects_all_time_frames_and_is_one_undo():
    image_data = np.ones((9, 9, 1, 3), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window._set_tool("contour")
    window.all_frames_toggle.setChecked(True)

    window._stroke_started("X-Y", 2, 2)
    window._stroke_moved("X-Y", 6, 2)
    window._stroke_moved("X-Y", 6, 6)
    window._stroke_finished("X-Y", 2, 6)
    window._confirm_contour("X-Y")

    assert np.all(mask.data[4, 4, 0, :] == 1)
    assert np.all(mask.data[1, 1, 0, :] == 0)
    assert len(window._undo_stack) == 1
    window.undo()
    assert not np.any(mask.data)
    finish_window(window, mask)


def test_3d_lasso_uses_the_same_projected_region_in_all_time_frames():
    image_data = np.ones((7, 7, 2, 3), dtype=np.float32)
    mask_data = np.ones(image_data.shape, dtype=np.uint8)
    window, _image, mask = make_window(image_data, mask_data)
    selection = np.zeros(mask.data.shape[:3], dtype=bool)
    selection[2:5, 2:5, :] = True
    window.viewer_3d.lasso_voxel_mask = lambda *args, **kwargs: selection
    cleared = []
    window.viewer_3d.clear_lasso = lambda: cleared.append(None)
    window._set_tool("lasso")
    cleared.clear()
    window.all_frames_toggle.setChecked(True)

    window._lasso_3d_started()
    window._lasso_3d_finished([(1.0, 1.0), (5.0, 1.0), (5.0, 5.0)])

    assert np.all(mask.data[3, 3, :, :] == 0)
    assert np.all(mask.data[0, 0, :, :] == 1)
    assert cleared
    assert len(window._undo_stack) == 1
    finish_window(window, mask)


def test_picker_shortcut_tracks_hover_without_replacing_brush():
    image_data = np.ones((7, 7, 1, 1), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[4, 3, 0, 0] = 2
    window, _image, mask = make_window(image_data, mask_data)
    window.shortcuts["picker"] = "I"
    window._apply_shortcuts()
    window.isActiveWindow = lambda: True

    pressed = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_I,
        Qt.KeyboardModifier.NoModifier,
    )
    released = QKeyEvent(
        QEvent.Type.KeyRelease,
        Qt.Key.Key_I,
        Qt.KeyboardModifier.NoModifier,
    )

    assert window.tool_actions["picker"].shortcut().isEmpty()
    assert window.eventFilter(window, pressed)
    window._view_hovered("X-Y", 4, 3, True)
    assert window.active_label_value == 2
    assert window.tool == "brush"
    assert window.tool_actions["brush"].isChecked()
    window._stroke_started("X-Y", 2, 2)
    window._stroke_finished("X-Y", 2, 2)
    assert mask.data[2, 2, 0, 0] == 0
    assert window.eventFilter(window, released)
    assert not window._picker_held
    assert window.tool == "brush"
    finish_window(window, mask)


def test_hover_status_shows_voxel_ras_intensity_and_label():
    image_data = np.zeros((5, 6, 7, 3), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    image_data[1, 2, 3, 1] = 123.456
    mask_data[1, 2, 3, 1] = 2
    window, image, mask = make_window(image_data, mask_data)
    image.transform = AxisTransform(
        original_axis_for_canonical=(0, 1, 2, 3),
        flipped_canonical_axes=(False, False, False),
        spacing_xyz=(2.0, 3.0, 4.0),
        origin_ras=(10.0, 20.0, 30.0),
        direction_ras=np.asarray(
            (
                (0.0, -1.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.0, 1.0),
            )
        ),
    )
    mask.transform = image.transform
    window._set_language("en")
    window.cursor = [0, 0, 3, 1]

    window._view_hovered("X-Y", 1, 2, True)

    assert window.cursor_status.text() == (
        "X 2  Y 3  Z 4  T 2 | RAS (4, 22, 42) mm | "
        "Intensity 123.46 | Label 2"
    )

    image.data[4, 2, 3, 2] = 7.5
    mask.data[4, 2, 3, 2] = 1
    window.cursor = [0, 2, 3, 1]
    window._view_hovered("X-T", 4, 2, True)
    assert window.cursor_status.text() == (
        "X 5  Y 3  Z 4  T 3 | RAS (4, 28, 42) mm | "
        "Intensity 7.5 | Label 1"
    )

    mask.data[1, 2, 3, 1] = 1
    window._view_hovered("X-Y", 1, 2, True)
    window.refresh_views()
    assert window.cursor_status.text().endswith("Label 1")

    window._view_hovered("X-Y", 0, 0, False)
    assert window.cursor_status.text() == ""
    finish_window(window, mask)


def test_2d_views_do_not_show_hover_operation_tooltips():
    image_data = np.ones((5, 6, 2, 1), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )

    assert all(
        view.toolTip() == ""
        for view in [*window.slice_views.values(), window.temporal_view]
    )
    finish_window(window, mask)


def test_temporal_stretch_shortcut_cycles_the_persisted_display_scale():
    image_data = np.ones((5, 4, 2, 3), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window._set_temporal_time_stretch(1.0)
    window.shortcuts["temporal_stretch"] = "V"
    window.isActiveWindow = lambda: True
    window.refresh_views()
    pressed = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_V,
        Qt.KeyboardModifier.NoModifier,
    )

    assert window.eventFilter(window, pressed)
    assert window.temporal_view.time_stretch == 2.0
    assert window.temporal_view.getViewBox().state["aspectLocked"]
    assert window._temporal_time_stretch == 2.0
    assert "2x" in window.temporal_stretch_button.toolTip()
    assert window.temporal_view._data_rect is not None
    assert window.temporal_view._data_rect.height() == 6.0

    assert window.eventFilter(window, pressed)
    assert window.temporal_view.time_stretch == 4.0
    assert window.eventFilter(window, pressed)
    assert window.temporal_view.time_stretch == 1.0
    assert not window.temporal_view.getViewBox().state["aspectLocked"]
    finish_window(window, mask)


def test_hide_labels_hold_shortcut_hides_and_restores_every_2d_overlay():
    image_data = np.ones((5, 6, 2, 3), dtype=np.float32)
    mask_data = np.ones(image_data.shape, dtype=np.uint8)
    window, _image, mask = make_window(image_data, mask_data)
    window.shortcuts["hide_labels_hold"] = "H"
    window.isActiveWindow = lambda: True
    window._applied_threshold_mask = np.ones(image_data.shape, dtype=bool)
    window._applied_threshold_image = window.active_image
    window.refresh_views()
    views = [*window.slice_views.values(), window.temporal_view]
    pressed = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_H,
        Qt.KeyboardModifier.NoModifier,
    )
    released = QKeyEvent(
        QEvent.Type.KeyRelease,
        Qt.Key.Key_H,
        Qt.KeyboardModifier.NoModifier,
    )

    assert window.eventFilter(window, pressed)
    assert window._labels_hidden_held
    assert all(not view.mask_item.isVisible() for view in views)
    assert all(not view.applied_threshold_item.isVisible() for view in views)
    assert all(view.threshold_item.isVisible() for view in views)

    window.refresh_views()
    assert all(not view.mask_item.isVisible() for view in views)
    assert all(not view.applied_threshold_item.isVisible() for view in views)

    assert window.eventFilter(window, released)
    assert not window._labels_hidden_held
    assert all(view.mask_item.isVisible() for view in views)
    assert all(view.applied_threshold_item.isVisible() for view in views)
    finish_window(window, mask)


def test_enter_confirms_a_pending_contour():
    image_data = np.ones((7, 7, 1, 1), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.isActiveWindow = lambda: True
    window._pending_contour = type("Pending", (), {"plane": "X-Y"})()
    confirmed = []
    window._confirm_contour = lambda plane: confirmed.append(plane)
    pressed = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_Return,
        Qt.KeyboardModifier.NoModifier,
    )

    assert window.eventFilter(window, pressed)
    assert confirmed == ["X-Y"]
    window._pending_contour = None
    finish_window(window, mask)


def test_up_and_down_step_the_last_clicked_spatial_slice():
    image_data = np.zeros((9, 8, 7, 2), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.isActiveWindow = lambda: True
    window.cursor = [4, 3, 2, 1]
    window.refresh_views = lambda: None
    up = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_Up,
        Qt.KeyboardModifier.NoModifier,
    )
    down = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_Down,
        Qt.KeyboardModifier.NoModifier,
    )

    window.slice_views["X-Z"].viewActivated.emit("X-Z")
    assert window.eventFilter(window, up)
    assert window.cursor == [4, 4, 2, 1]

    window.slice_views["Y-Z"].viewActivated.emit("Y-Z")
    assert window.eventFilter(window, down)
    assert window.cursor == [3, 4, 2, 1]
    finish_window(window, mask)


def test_seed_grow_action_closes_panel_and_restores_previous_tool():
    image_data = np.ones((7, 7, 1, 1), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window._update_enabled_state()

    window.tool_actions["grow"].trigger()
    assert window.tool == "grow"
    assert not window.grow_dock.isHidden()

    window.tool_actions["grow"].trigger()
    assert window.tool == "brush"
    assert window.tool_actions["brush"].isChecked()
    assert window.grow_dock.isHidden()
    finish_window(window, mask)


def test_morphology_respects_selected_label_and_current_frame_and_undoes():
    image_data = np.ones((7, 7, 1, 2), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[1:3, 1:3, 0, :] = 1
    mask_data[5, 5, 0, :] = 1
    mask_data[6, 0, 0, :] = 2
    window, _image, mask = make_window(image_data, mask_data)
    window.cursor[3] = 0
    window.active_label_value = 1
    window.morphology_panel.minimum_volume.setValue(2.0)
    original = mask.data.copy()

    window._apply_morphology()

    assert mask.data[5, 5, 0, 0] == 0
    assert mask.data[5, 5, 0, 1] == 1
    assert np.all(mask.data[6, 0, 0, :] == 2)
    assert len(window._undo_stack) == 1

    window.undo()
    assert np.array_equal(mask.data, original)

    window.morphology_panel.labels_scope.setCurrentIndex(1)
    window.morphology_panel.component_scope.setCurrentIndex(1)
    window._apply_morphology()
    assert np.all(mask.data[5, 5, 0, :] == 0)
    assert np.all(mask.data[6, 0, 0, :] == 0)
    assert np.all(mask.data[1:3, 1:3, 0, :] == 1)

    window.undo()
    assert np.array_equal(mask.data, original)
    finish_window(window, mask)


def test_toolbar_uses_one_import_action_for_images_and_labels():
    image_data = np.ones((3, 3, 1, 1), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )

    assert window.import_action in window.file_menu.actions()
    assert window.close_all_action in window.file_menu.actions()
    assert window.close_all_action.shortcut().toString() == "Ctrl+W"
    assert not hasattr(window, "open_image_action")
    assert not hasattr(window, "open_mask_action")
    finish_window(window, mask)


def test_close_all_files_clears_the_complete_workspace(monkeypatch):
    image_data = np.ones((5, 4, 3, 2), dtype=np.float32)
    window, image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.refresh_views(update_3d=True)
    mask.dirty = True
    window._applied_threshold_mask = np.ones(image_data.shape, dtype=bool)
    window._applied_threshold_image = image
    window._undo_stack.append(object())
    window._redo_stack.append(object())
    window._last_clicked_slice_plane = "X-Z"
    monkeypatch.setattr(
        "spatiotemporal_labeler.ui.main_window.QMessageBox.warning",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Discard,
    )

    assert window.close_all_files()

    assert window.images == []
    assert window.masks == []
    assert window.image_combo.count() == 0
    assert window.mask_combo.count() == 0
    assert window._mask_labels == {}
    assert window._image_levels == {}
    assert window._applied_threshold_mask is None
    assert window._applied_threshold_image is None
    assert window._undo_stack == []
    assert window._redo_stack == []
    assert window.cursor == [0, 0, 0, 0]
    assert window._last_clicked_slice_plane is None
    assert not window.close_all_action.isEnabled()
    assert window.axis_slider.maximum() == 0
    assert window.label_panel.list_widget.count() == 0
    assert all(view.image_item.image is None for view in window.slice_views.values())
    assert window.temporal_view.image_item.image is None
    assert window.viewer_3d._surface_state is None
    assert window.viewer_3d._cursor_state is None

    mask.dirty = False
    window.images.append(image)
    window.image_combo.addItem("reloaded image")
    window.masks.append(mask)
    window._mask_labels[id(mask)] = {1: default_label(1)}
    window.mask_combo.addItem("reloaded labels")
    window.refresh_views()
    assert all(view.image_item.image is not None for view in window.slice_views.values())
    assert window.temporal_view.image_item.image is not None
    assert window.close_all_action.isEnabled()
    finish_window(window, mask)


def test_close_all_files_cancel_preserves_unsaved_workspace(monkeypatch):
    image_data = np.ones((3, 3, 1, 1), dtype=np.float32)
    window, image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    mask.dirty = True
    monkeypatch.setattr(
        "spatiotemporal_labeler.ui.main_window.QMessageBox.warning",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Cancel,
    )

    assert not window.close_all_files()
    assert window.images == [image]
    assert window.masks == [mask]
    assert window.image_combo.count() == 1
    assert window.mask_combo.count() == 1
    mask.dirty = False
    finish_window(window, mask)


def test_close_all_files_saves_dirty_masks_before_reset(monkeypatch):
    image_data = np.ones((3, 3, 1, 1), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    mask.dirty = True
    saved = []
    monkeypatch.setattr(
        "spatiotemporal_labeler.ui.main_window.QMessageBox.warning",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Save,
    )
    window._save_specific_mask = lambda candidate: saved.append(candidate) or True

    assert window.close_all_files()
    assert saved == [mask]
    assert window.images == []
    assert window.masks == []
    mask.dirty = False
    finish_window(window, mask)


def test_loading_3d_labels_can_copy_all_frames_or_target_one(monkeypatch):
    ensure_application()
    window = MainWindow()
    image = make_sequence(np.ones((5, 6, 1, 4), dtype=np.float32))
    window.images.append(image)
    window.image_combo.addItem("image")
    source_data = np.zeros((5, 6, 1, 1), dtype=np.uint8)
    source_data[2:4, 2:5, 0, 0] = 1
    source = make_sequence(source_data)
    source.transform = AxisTransform(
        original_axis_for_canonical=(0, 1, 2, 3),
        flipped_canonical_axes=(False, False, False),
        spacing_xyz=(1.0, 1.0, 1.0),
        origin_ras=(0.0, 0.0, 0.0),
        direction_ras=np.eye(3),
        original_ndim=3,
    )
    monkeypatch.setattr(Sequence4D, "load", lambda _path: source)

    copied = window.load_mask("source.seg.nrrd", frame_mapping=None)
    assert copied is not None
    assert copied.data.shape == image.data.shape
    assert np.all(copied.data == copied.data[..., [0]])

    targeted = window.load_mask("source.seg.nrrd", frame_mapping=2)
    assert targeted is not None
    assert not np.any(targeted.data[..., :2])
    assert np.array_equal(targeted.data[..., 2], source.data[..., 0])
    assert not np.any(targeted.data[..., 3])
    copied.dirty = False
    finish_window(window, targeted)


def test_threshold_and_window_sliders_update_live_and_are_independent():
    image_data = np.zeros((7, 7, 1, 1), dtype=np.float32)
    image_data[3:, :, :, :] = 10.0
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.cursor = [3, 3, 0, 0]
    assert window.threshold_panel.parent() is not window.grow_panel.parent()
    window.threshold_dock.show()
    window.threshold_panel.set_bounds(0.0, 10.0)
    before = int(window._threshold_selection().sum())

    assert window.threshold_panel.lower.suffix() == " %"
    assert window.threshold_panel.lower.singleStep() == 0.01
    assert window.threshold_panel.lower_slider.maximum() == 10_000
    assert window.threshold_panel.lower_slider.orientation() == Qt.Orientation.Horizontal
    assert window.grow_panel.tolerance_control.slider.orientation() == Qt.Orientation.Horizontal
    assert window.grow_panel.tolerance.minimum() == 0.0
    assert window.grow_panel.tolerance.maximum() == 10.0
    assert window.grow_panel.tolerance.value() == 0.5
    assert window.grow_panel.max_displacement_control.slider.orientation() == Qt.Orientation.Horizontal
    assert window.grow_panel.motion_smoothness.value() == 1.0
    assert window.grow_panel.max_motion_change.value() == 2.4
    assert window.grow_panel.max_motion_change.suffix() == " mm"
    window.threshold_panel.lower_slider.setValue(5_000)

    after = int(window._threshold_selection().sum())
    preview = window.slice_views["X-Y"].threshold_item.image
    assert after < before
    assert preview is not None
    assert np.any(preview[..., 3] > 0)

    window.grow_panel.tolerance.setValue(0.1234)
    assert window.grow_panel.tolerance.value() == 0.1234
    assert window.grow_panel.tolerance.singleStep() == 0.0001

    full_refreshes = []
    window.refresh_views = lambda *args, **kwargs: full_refreshes.append(None)
    old_levels = window._levels
    window.window_level_panel.level_control.slider.setValue(750)

    assert window._levels != old_levels
    assert full_refreshes == []
    finish_window(window, mask)


def test_all_slider_tracks_are_horizontal():
    app = ensure_application()
    grow_panel = RegionGrowPanel()
    threshold_panel = ThresholdPanel()
    grow_panel.resize(320, 760)
    threshold_panel.resize(320, 760)
    grow_panel.show()
    threshold_panel.show()
    app.processEvents()

    grow_slider = grow_panel.tolerance_control.slider
    displacement_slider = grow_panel.max_displacement_control.slider
    threshold_lower = threshold_panel.lower_slider
    threshold_upper = threshold_panel.upper_slider
    assert grow_slider.width() > 128
    assert displacement_slider.width() > 128
    assert threshold_lower.width() > 128
    assert threshold_upper.width() > 128

    grow_panel.close()
    threshold_panel.close()
    grow_panel.deleteLater()
    threshold_panel.deleteLater()


def test_morphology_4d_scope_keeps_components_connected_across_time():
    image_data = np.ones((7, 7, 1, 3), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[1, 1, 0, :] = 1
    mask_data[5, 5, 0, 1] = 1
    window, _image, mask = make_window(image_data, mask_data)
    window.active_label_value = 1
    window.morphology_panel.minimum_volume.setValue(2.0)
    window.morphology_panel.component_scope.setCurrentIndex(
        window.morphology_panel.component_scope.findData("whole_4d")
    )

    window._apply_morphology()

    assert np.all(mask.data[1, 1, 0, :] == 1)
    assert mask.data[5, 5, 0, 1] == 0
    assert len(window._undo_stack) == 1
    finish_window(window, mask)


def test_selecting_threshold_method_calculates_without_a_button():
    image_data = np.zeros((8, 8, 2, 1), dtype=np.float32)
    image_data[4:, :, :, :] = 10.0
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    panel = window.threshold_panel

    panel.method.setCurrentIndex(panel.method.findData("otsu"))

    assert not hasattr(panel, "auto_button")
    assert 0.0 < panel.lower.value() < 100.0
    assert panel.upper.value() == 100.0
    lower, upper = panel.intensity_bounds
    assert 0.0 < lower < 10.0
    assert upper == 10.0
    finish_window(window, mask)


def test_threshold_percentages_preserve_tiny_intensity_ranges():
    image_data = np.linspace(1.23456789, 1.23456799, 16, dtype=np.float64).reshape(
        (4, 4, 1, 1)
    )
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    panel = window.threshold_panel

    panel.lower_slider.setValue(3_750)
    lower, upper = panel.intensity_bounds

    expected = image_data.min() + 0.375 * (image_data.max() - image_data.min())
    assert panel.lower.value() == 37.5
    assert panel.upper.value() == 100.0
    assert np.isclose(lower, expected, rtol=0.0, atol=1e-14)
    assert upper == image_data.max()
    finish_window(window, mask)


def test_local_threshold_preview_only_computes_the_current_frame():
    image_data = np.linspace(0.0, 10.0, 7 * 7 * 3 * 4, dtype=np.float32).reshape(
        (7, 7, 3, 4)
    )
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    panel = window.threshold_panel
    window.threshold_dock.show()
    panel.method.blockSignals(True)
    panel.method.setCurrentIndex(panel.method.findData("local_gaussian"))
    panel.method.blockSignals(False)
    window.cursor[3] = 2
    window._invalidate_threshold()
    window._threshold_selection = lambda: (_ for _ in ()).throw(
        AssertionError("live preview requested the full 4D threshold")
    )

    window.refresh_views()

    assert set(window._threshold_frame_cache) == {2}
    assert window.slice_views["X-Y"].threshold_item.image is not None
    finish_window(window, mask)


def test_spatial_thresholded_brush_does_not_request_all_frames():
    image_data = np.ones((7, 7, 2, 3), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.threshold_panel.set_percent_bounds(0.0, 100.0)
    window.cursor = [3, 3, 0, 0]
    window._apply_threshold_mask()
    window._threshold_selection = lambda: (_ for _ in ()).throw(
        AssertionError("spatial brush recomputed an applied threshold mask")
    )

    window._stroke_started("X-Y", 3, 3)
    window._stroke_finished("X-Y", 3, 3)

    assert mask.data[3, 3, 0, 0] == 1
    assert mask.data[3, 3, 0, 0] == 1
    finish_window(window, mask)


def test_middle_drag_window_level_direction_and_preview_plane_follow_shift():
    image_data = np.linspace(0.0, 100.0, 5 * 6 * 7 * 8, dtype=np.float32).reshape(
        (5, 6, 7, 8)
    )
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window._levels = (25.0, 75.0)
    window._image_value_range = (0.0, 100.0)
    window.window_level_panel.set_image_range(0.0, 100.0)

    window._adjust_window_level(20.0, -10.0)

    assert window._levels == (25.0, 85.0)
    assert window.window_level_panel.level.value() == 55.0
    assert window.window_level_panel.width.value() == 60.0

    window._navigate_in_plane("X-Z", 2, 3)
    assert window.image_previews.plane == "X-Z"
    window._temporal_cursor_requested("Y-T", 4, 6)
    assert window.image_previews.plane == "Y-T"
    finish_window(window, mask)


def test_window_levels_follow_each_image_between_main_view_and_preview():
    first_data = np.linspace(0.0, 100.0, 5 * 6 * 7 * 2, dtype=np.float32).reshape(
        (5, 6, 7, 2)
    )
    window, first_image, mask = make_window(
        first_data, np.zeros(first_data.shape, dtype=np.uint8)
    )
    second_image = make_sequence(first_data + 1000.0)
    window.images.append(second_image)
    window.image_combo.addItem("second image")
    window._rebuild_image_previews()
    window._window_level_changed(45.0, 30.0)
    first_levels = (30.0, 60.0)
    second_plot = window.image_previews._plots[1]

    second_plot._adjust_window_level(20.0, -10.0)
    preview_levels = second_plot.levels

    assert window._image_levels[id(first_image)] == first_levels
    assert window._image_levels[id(second_image)] == preview_levels
    assert window.preview_splitter.indexOf(window.view_grid) == 0
    assert window.preview_splitter.indexOf(window.image_previews) == 1

    second_plot.activated.emit(1)

    assert window.active_image is second_image
    assert window._levels == preview_levels
    window._window_level_changed(1100.0, 50.0)
    window.image_combo.setCurrentIndex(0)
    assert window._levels == first_levels
    window.image_combo.setCurrentIndex(1)
    assert window._levels == (1075.0, 1125.0)
    finish_window(window, mask)


def test_main_window_syncs_active_labels_and_hide_state_to_other_image_preview():
    image_data = np.ones((5, 6, 2, 2), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[2, 3, 1, 0] = 1
    window, _first_image, mask = make_window(image_data, mask_data)
    window.cursor = [2, 3, 1, 0]
    second_image = make_sequence(image_data + 10.0)
    window.images.append(second_image)
    window.image_combo.addItem("second image")

    window._rebuild_image_previews()

    plot = window.image_previews._plots[1]
    assert plot.mask_item.image[3, 2, 3] > 0
    plot.set_mask_overlay(None, None, 1.0)
    assert plot.mask_item.image is None
    assert not window.isVisible()
    window.refresh_views()
    assert plot.mask_item.image[3, 2, 3] > 0
    window._set_labels_hidden_held(True)
    assert not plot.mask_item.isVisible()
    window._set_labels_hidden_held(False)
    assert plot.mask_item.isVisible()
    finish_window(window, mask)


def test_reset_shortcut_prefers_the_hovered_image_preview(monkeypatch):
    image_data = np.ones((5, 6, 2, 1), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.shortcuts["reset_view"] = "R"
    window.isActiveWindow = lambda: True
    main_resets = []
    monkeypatch.setattr(
        window.image_previews,
        "reset_hovered_preview",
        lambda _watched=None: True,
    )
    monkeypatch.setattr(window, "_reset_2d_views", lambda: main_resets.append(None))
    pressed = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_R,
        Qt.KeyboardModifier.NoModifier,
    )

    assert window.eventFilter(window, pressed)
    assert main_resets == []
    finish_window(window, mask)


def test_time_navigation_queues_all_visible_labels():
    image_data = np.zeros((5, 5, 2, 3), dtype=np.float32)
    mask_data = np.zeros(image_data.shape, dtype=np.uint8)
    mask_data[1:3, 1:3, :, :] = 1
    mask_data[3:5, 3:5, :, :] = 2
    window, _image, mask = make_window(image_data, mask_data)
    calls = []
    window.viewer_3d.set_mask = lambda frame, **kwargs: calls.append(
        (np.asarray(frame), kwargs)
    )
    window.cursor[3] = 1

    window._refresh_navigation_3d()

    assert len(calls) == 1
    assert set(calls[0][1]["labels"]) == {1, 2}
    assert calls[0][1]["immediate"] is False
    finish_window(window, mask)


def test_3d_rendering_toggle_defaults_on_and_stops_surface_requests():
    image_data = np.zeros((5, 5, 2, 2), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    refreshes = []
    window._refresh_3d = lambda *args, **kwargs: refreshes.append((args, kwargs))

    assert window.render_toggle.isChecked()
    assert window.viewer_3d.rendering_enabled

    window.render_toggle.setChecked(False)
    assert not window.viewer_3d.rendering_enabled
    assert refreshes == []

    window.render_toggle.setChecked(True)
    assert window.viewer_3d.rendering_enabled
    assert len(refreshes) == 1

    window._set_language("zh_CN")
    assert window.language == "en"
    assert window.render_toggle.text() == "Show"
    assert not any(action.text() in {"Language", "语言"} for action in window.view_menu.actions())
    finish_window(window, mask)


def test_double_click_maximizes_across_the_full_two_by_two_panel():
    ensure_application()
    image_data = np.zeros((7, 7, 2, 1), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.view_grid.resize(800, 600)
    window.view_grid_layout.setGeometry(window.view_grid.rect())
    target = window.slice_views["X-Y"]
    normal_width = target.width()

    window._view_double_clicked("X-Y")
    window.view_grid_layout.setGeometry(window.view_grid.rect())

    assert target.width() > normal_width * 1.7
    assert target.width() >= window.view_grid.width() - 4
    assert target.height() >= window.view_grid.height() - 4
    assert window.slice_views["X-Z"].isHidden()

    window._view_double_clicked("X-Y")
    window.view_grid_layout.setGeometry(window.view_grid.rect())

    assert not window.slice_views["X-Z"].isHidden()
    assert not window.temporal_panel.isHidden()
    finish_window(window, mask)


def test_3d_viewer_builds_one_binary_surface_actor_per_label():
    ensure_application()
    viewer = Mask3DViewer()
    frame = np.zeros((8, 8, 8), dtype=np.uint8)
    frame[1:4, 1:4, 1:4] = 1
    frame[5:7, 5:7, 5:7] = 2
    labels = {1: default_label(1), 2: default_label(2)}
    labels[1].opacity = 0.4

    viewer.set_mask(frame, labels=labels, immediate=True, global_opacity=0.5)

    assert set(viewer.segment_pipelines) == {1, 2}
    first = viewer.segment_pipelines[1]
    second = viewer.segment_pipelines[2]
    assert first.actor is not second.actor
    assert first.mapper.GetScalarVisibility() == 0
    assert first.decimator.GetTargetReduction() > 0.0
    assert np.isclose(first.actor.GetProperty().GetOpacity(), 0.2)
    viewer.close()
    viewer.deleteLater()


def test_3d_viewer_surface_opacity_is_independent_from_label_opacity():
    ensure_application()
    viewer = Mask3DViewer()
    frame = np.zeros((6, 6, 6), dtype=np.uint8)
    frame[1:5, 1:5, 1:5] = 1
    labels = {1: default_label(1)}
    labels[1].opacity = 0.8

    viewer.set_surface_opacity(0.25, render=False)
    viewer.set_mask(frame, labels=labels, immediate=True, global_opacity=0.5)

    assert np.isclose(
        viewer.segment_pipelines[1].actor.GetProperty().GetOpacity(), 0.1
    )
    viewer.close()
    viewer.deleteLater()


def test_3d_viewer_rebuilds_only_dirty_labels(monkeypatch):
    ensure_application()
    viewer = Mask3DViewer()
    frame = np.zeros((8, 8, 8), dtype=np.uint8)
    frame[1:4, 1:4, 1:4] = 1
    frame[5:7, 5:7, 5:7] = 2
    labels = {1: default_label(1), 2: default_label(2)}
    requested = []
    build_meshes = viewer_3d_module._build_surface_meshes

    def record_request(state, values, settings):
        requested.append(set(values))
        return build_meshes(state, values, settings)

    monkeypatch.setattr(viewer_3d_module, "_build_surface_meshes", record_request)
    viewer.set_mask(frame, labels=labels, immediate=True, cache_key=("mask", 0))
    frame[2, 2, 2] = 0
    viewer.set_mask(
        frame,
        labels=labels,
        immediate=True,
        dirty_values={1},
        cache_key=("mask", 0),
    )

    assert requested == [{1, 2}, {1}]
    assert viewer.segment_pipelines[2].actor.GetVisibility()
    viewer.close()
    viewer.deleteLater()


def test_3d_viewer_discards_stale_background_results():
    ensure_application()
    viewer = Mask3DViewer()
    frame = np.zeros((6, 6, 6), dtype=np.uint8)
    frame[1:5, 1:5, 1:5] = 1
    labels = {1: default_label(1)}
    try:
        viewer.set_mask(frame, labels=labels, cache_key=("mask", 0))
        viewer._timer.stop()
        stale_request = viewer._pending
        assert stale_request is not None

        viewer.set_mask(frame, labels=labels, cache_key=("mask", 1))
        viewer._timer.stop()
        current_request = viewer._pending
        assert current_request is not None

        viewer._apply_surface_result(stale_request, {}, 1.0)
        assert viewer._rendered_cache_key is None

        viewer._apply_surface_result(current_request, {}, 1.0)
        assert viewer._rendered_cache_key == ("mask", 1)
    finally:
        viewer.close()
        viewer.deleteLater()


def test_3d_viewer_keeps_camera_fixed_for_frames_on_the_same_grid():
    ensure_application()
    viewer = Mask3DViewer()
    first = np.zeros((8, 8, 8), dtype=np.uint8)
    first[1:3, 1:3, 1:3] = 1
    second = np.zeros_like(first)
    second[5:7, 5:7, 5:7] = 1
    labels = {1: default_label(1)}
    scene_key = ("mask", "spatial-grid")
    scene_bounds = (-0.5, 7.5, -0.5, 7.5, -0.5, 7.5)
    try:
        viewer.set_mask(
            first,
            labels=labels,
            immediate=True,
            cache_key=("mask", 0),
            scene_key=scene_key,
            scene_bounds=scene_bounds,
        )
        camera = viewer.renderer.GetActiveCamera()
        first_state = (
            np.asarray(camera.GetPosition()),
            np.asarray(camera.GetFocalPoint()),
            camera.GetParallelScale(),
        )

        viewer.set_mask(
            second,
            labels=labels,
            immediate=True,
            cache_key=("mask", 1),
            scene_key=scene_key,
            scene_bounds=scene_bounds,
        )

        assert np.allclose(camera.GetPosition(), first_state[0])
        assert np.allclose(camera.GetFocalPoint(), first_state[1])
        assert camera.GetParallelScale() == first_state[2]
    finally:
        viewer.close()
        viewer.deleteLater()


def test_3d_viewer_uses_a_fast_mesh_while_time_navigation_is_active():
    ensure_application()
    viewer = Mask3DViewer()
    frame = np.zeros((8, 8, 8), dtype=np.uint8)
    frame[1:7, 1:7, 1:7] = 1
    try:
        viewer.set_mask(
            frame,
            labels={1: default_label(1)},
            cache_key=("mask", 1),
            interactive=True,
        )
        request = viewer._active_request
        assert request is not None
        assert request.settings.smoothing == 0
        assert request.settings.detail == "performance"
    finally:
        viewer.close()
        viewer.deleteLater()


def test_3d_viewer_uses_non_inertial_trackball_interaction():
    ensure_application()
    viewer = Mask3DViewer()

    style = viewer.vtk_widget.GetRenderWindow().GetInteractor().GetInteractorStyle()

    assert style.GetClassName() == "vtkInteractorStyleTrackballCamera"
    assert style.GetUseTimers() == 0
    assert viewer.cursor_renderer.GetInteractive() == 0
    assert style.HasObserver("InteractionEvent")
    viewer.close()
    viewer.deleteLater()


def test_3d_viewer_starts_in_coronal_right_to_left_orientation():
    ensure_application()
    viewer = Mask3DViewer()
    camera = viewer.renderer.GetActiveCamera()
    view_direction = np.asarray(camera.GetDirectionOfProjection())
    view_up = np.asarray(camera.GetViewUp())
    screen_right = np.cross(view_direction, view_up)

    assert np.allclose(view_direction, (0.0, -1.0, 0.0))
    assert np.allclose(view_up, (0.0, 0.0, 1.0))
    assert np.allclose(screen_right, (-1.0, 0.0, 0.0))
    viewer.close()
    viewer.deleteLater()


def test_3d_left_drag_is_reserved_for_lasso_and_alt_left_reaches_rotation():
    ensure_application()
    viewer = Mask3DViewer()

    def mouse_event(
        event_type: QEvent.Type,
        button: Qt.MouseButton,
        buttons: Qt.MouseButton,
        modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    ) -> QMouseEvent:
        return QMouseEvent(
            event_type,
            QPointF(8.0, 8.0),
            QPointF(8.0, 8.0),
            QPointF(8.0, 8.0),
            button,
            buttons,
            modifiers,
        )

    plain_press = mouse_event(
        QEvent.Type.MouseButtonPress,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
    )
    assert viewer.eventFilter(viewer.vtk_widget, plain_press)

    alt_press = mouse_event(
        QEvent.Type.MouseButtonPress,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.AltModifier,
    )
    assert not viewer.eventFilter(viewer.vtk_widget, alt_press)
    assert viewer._alt_rotate_active
    alt_release = mouse_event(
        QEvent.Type.MouseButtonRelease,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.AltModifier,
    )
    assert not viewer.eventFilter(viewer.vtk_widget, alt_release)
    assert not viewer._alt_rotate_active

    started = []
    finished = []
    viewer.set_lasso_enabled(True)
    viewer.lassoStarted.connect(lambda: started.append(None))
    viewer.lassoFinished.connect(lambda points: finished.append(points))
    assert viewer.eventFilter(viewer.vtk_widget, plain_press)
    plain_release = mouse_event(
        QEvent.Type.MouseButtonRelease,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
    )
    assert viewer.eventFilter(viewer.vtk_widget, plain_release)
    assert started and finished
    assert viewer._lasso_points == []
    viewer.close()
    viewer.deleteLater()


def test_3d_rotation_keeps_visible_surface_inside_the_clipping_range():
    ensure_application()
    viewer = Mask3DViewer()
    frame = np.zeros((20, 24, 28), dtype=np.uint8)
    frame[2:18, 3:21, 4:25] = 1
    viewer.set_mask(
        frame,
        spacing=(1.5, 2.0, 2.5),
        labels={1: default_label(1)},
        immediate=True,
    )
    camera = viewer.renderer.GetActiveCamera()
    camera.Azimuth(137.0)
    camera.Elevation(41.0)
    camera.OrthogonalizeViewUp()

    viewer.interaction_style.InvokeEvent("InteractionEvent")

    bounds = viewer.renderer.ComputeVisiblePropBounds()
    corners = np.asarray(
        [
            (x, y, z)
            for x in bounds[:2]
            for y in bounds[2:4]
            for z in bounds[4:6]
        ]
    )
    camera_position = np.asarray(camera.GetPosition())
    view_direction = np.asarray(camera.GetDirectionOfProjection())
    depths = (corners - camera_position) @ view_direction
    near, far = camera.GetClippingRange()
    assert near < float(np.min(depths))
    assert far > float(np.max(depths))
    viewer.close()
    viewer.deleteLater()


def test_locator_drag_updates_the_shared_spatial_cursor():
    image_data = np.zeros((9, 8, 7, 2), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.cursor = [1, 2, 3, 0]

    window.slice_views["X-Y"].locatorDragged.emit("X", 6)

    assert window.cursor == [6, 2, 3, 0]
    finish_window(window, mask)


def test_brush_updates_all_2d_overlays_and_defers_3d_until_release():
    image_data = np.zeros((12, 12, 2, 3), dtype=np.float32)
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    window.cursor = [4, 4, 0, 0]
    full_refreshes = []
    surface_refreshes = []
    overlay_refreshes = {plane: [] for plane in ("X-Y", "X-Z", "Y-Z", "X-T")}
    window.refresh_views = lambda *args, **kwargs: full_refreshes.append(None)
    window._refresh_3d = lambda *args, **kwargs: surface_refreshes.append(None)
    for plane, view in window.slice_views.items():
        view.set_mask_overlay = (
            lambda data, labels, *args, plane=plane, **kwargs: overlay_refreshes[plane].append(
                np.asarray(data).copy()
            )
        )
    window.temporal_view.set_mask_overlay = (
        lambda data, labels, *args, **kwargs: overlay_refreshes["X-T"].append(
            np.asarray(data).copy()
        )
    )

    window._stroke_started("X-Y", 4, 4)
    window._stroke_moved("X-Y", 8, 8)

    assert {plane: len(refreshes) for plane, refreshes in overlay_refreshes.items()} == {
        plane: 2 for plane in overlay_refreshes
    }
    assert overlay_refreshes["X-Y"][-1][8, 8] == 1
    assert overlay_refreshes["X-Z"][-1][8, 0] == 1
    assert overlay_refreshes["Y-Z"][-1][8, 0] == 1
    assert overlay_refreshes["X-T"][-1][8, 0] == 1
    assert window._stroke_bounds == (slice(1, 12), slice(1, 12), slice(0, 1))
    assert full_refreshes == []
    assert surface_refreshes == []

    window._stroke_finished("X-Y", 8, 8)

    assert {plane: len(refreshes) for plane, refreshes in overlay_refreshes.items()} == {
        plane: 2 for plane in overlay_refreshes
    }
    assert full_refreshes == []
    assert len(surface_refreshes) == 1
    finish_window(window, mask)


def test_full_threshold_range_keeps_extrema_missed_by_display_sampling():
    image_data = np.ones((100, 100, 51, 2), dtype=np.float32)
    image_data.flat[1] = 125.0
    image_data.flat[3] = -13.0
    image_data.flat[5:10:2] = [np.nan, np.inf, -np.inf]
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    try:
        panel = window.threshold_panel
        assert panel.intensity_bounds == (-13.0, 125.0)
        panel.set_percent_bounds(10.0, 100.0)
        window._apply_threshold_mask()
        assert window._applied_threshold_mask.flat[1]
        assert not window._applied_threshold_mask.flat[3]

        panel.set_percent_bounds(0.0, 100.0)
        window._apply_threshold_mask()
        assert np.array_equal(window._applied_threshold_mask, np.isfinite(image_data))
    finally:
        finish_window(window, mask)


def test_threshold_percentage_endpoints_do_not_round_inward():
    ensure_application()
    panel = ThresholdPanel()
    try:
        panel.set_image_range(-1.0, 0.2)
        assert panel.intensity_bounds == (-1.0, 0.2)
    finally:
        panel.deleteLater()


def test_automatic_threshold_keeps_upper_open_across_frames():
    image_data = np.zeros((8, 8, 2, 2), dtype=np.float32)
    image_data[4:, :, :, 0] = 10.0
    image_data[4:, :, :, 1] = 100.0
    window, _image, mask = make_window(
        image_data, np.zeros(image_data.shape, dtype=np.uint8)
    )
    try:
        window.cursor[3] = 0
        panel = window.threshold_panel
        panel.method.setCurrentIndex(panel.method.findData("otsu"))
        assert panel.upper.value() == 100.0
        window._apply_threshold_mask()
        assert np.all(window._applied_threshold_mask[4:, :, :, :])
    finally:
        finish_window(window, mask)
