import os

os.environ.setdefault("QT_QPA_PLATFORM", "minimal")

import nibabel as nib
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from spatiotemporal_labeler.io import Sequence4D
from spatiotemporal_labeler.ui import MainWindow


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_import_nifti_4d_with_3d_labels_then_save(tmp_path, monkeypatch, suffix):
    application = QApplication.instance() or QApplication([])
    application.setQuitOnLastWindowClosed(False)
    application.setOrganizationName("SpatioTemporalLabelerTests")
    application.setApplicationName("SpatioTemporalLabelerTests")
    image_data = np.ones((4, 5, 6, 3), dtype=np.float32)
    image_data[..., 2] = 9
    affine = np.array([[0, 0, -4, 20], [2, 0, 0, -10], [0, 3, 0, 30], [0, 0, 0, 1]])
    image_path = tmp_path / ("dynamic" + suffix)
    label_path = tmp_path / ("labels" + suffix)
    saved_path = tmp_path / ("edited" + suffix)
    nib.save(nib.Nifti1Image(image_data, affine), image_path)
    labels = np.zeros((4, 5, 6), dtype=np.uint8)
    labels[1:3, 2:4, 3:5] = 2
    nib.save(nib.Nifti1Image(labels, affine), label_path)
    window = MainWindow()
    try:
        window.viewer_3d.set_rendering_enabled(False)
        image = window.load_image(image_path)
        mapped = window.load_mask(label_path, frame_mapping=None)
        assert window.active_mask is mapped
        assert image.data.shape == (6, 4, 5, 3)
        assert window.cursor[3] == 2
        assert image.compatible_with(mapped)
        assert mapped.path is None
        assert mapped.data.shape == image.data.shape
        canonical_labels = Sequence4D.load(label_path).data[..., 0]
        for frame in range(3):
            np.testing.assert_array_equal(mapped.data[..., frame], canonical_labels)
        window.cursor[3] = 1
        window.temporal_mode.setCurrentText("X-T")
        window.refresh_views()
        np.testing.assert_array_equal(
            window.temporal_view.image_item.image,
            image.data[:, window.cursor[1], window.cursor[2], :].T,
        )
        assert np.max(window.slice_views["X-Y"].image_item.image) == 1
        mapped.data[1, 2, 3, 1] = 5
        mapped.dirty = True
        dialogs = []
        def choose_destination(*args):
            dialogs.append(args[-1])
            return str(saved_path), args[-1]
        monkeypatch.setattr(
            "spatiotemporal_labeler.ui.main_window.QFileDialog.getSaveFileName", choose_destination
        )
        assert window.save_mask()
        assert "*.nii.gz" in dialogs[0] and "*.nii" in dialogs[0]
        saved = nib.load(saved_path)
        assert saved.shape == image_data.shape
        assert saved.get_data_dtype() == np.dtype("uint8")
        np.testing.assert_allclose(saved.affine, affine)
        np.testing.assert_array_equal(Sequence4D.load(saved_path).data, mapped.data)
        # Mapping must not overwrite the 3D source.
        np.testing.assert_array_equal(np.asanyarray(nib.load(label_path).dataobj), labels)
    finally:
        for mask in window.masks:
            mask.dirty = False
        window.close()
        window.deleteLater()