from __future__ import annotations

import itertools

import nibabel as nib
import nrrd
import numpy as np
import pytest

from spatiotemporal_labeler.io import NiftiTransform, Sequence4D, SequenceFormatError


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
@pytest.mark.parametrize("signs", list(itertools.product((-1, 1), repeat=3)))
def test_nifti_4d_reorients_space_without_mixing_time(tmp_path, order, signs):
    source = np.arange(3 * 4 * 5 * 2, dtype=np.int16).reshape(3, 4, 5, 2)
    affine = np.eye(4)
    affine[:3, :3] = np.eye(3)[:, order] @ np.diag(np.array(signs) * [2, 3, 4])
    affine[:3, 3] = [15, -23, 42]
    source_path = tmp_path / "image.nii.gz"
    nib.save(nib.Nifti1Image(source, affine), source_path)

    sequence = Sequence4D.load(source_path)
    spatial_order = np.argsort(order)
    expected = source.transpose((*spatial_order, 3))
    for axis, original_axis in enumerate(spatial_order):
        if signs[original_axis] < 0:
            expected = np.flip(expected, axis=axis)
    np.testing.assert_array_equal(sequence.data, expected)
    assert sequence.frame_count == 2
    assert sequence.data.flags.c_contiguous
    assert sequence.data.flags.writeable

    # Voxel values encode their source indices, providing an independent check
    # of the physical position after spatial permutation and flips.
    for point in [(0, 0, 0), tuple(n - 1 for n in sequence.shape_xyz)]:
        source_index = np.unravel_index(int(sequence.data[(*point, 1)]), source.shape)
        expected_world = affine @ np.array([*source_index[:3], 1])
        actual_world = np.array(sequence.transform.origin_ras) + (
            sequence.transform.direction_ras @ (np.array(point) * sequence.spacing_xyz)
        )
        np.testing.assert_allclose(actual_world, expected_world[:3])

    # An edit in one time frame must return to the same source voxel and frame.
    sequence.data[0, 0, 0, 1] = 999
    source_index = np.unravel_index(int(expected[0, 0, 0, 1]), source.shape)
    expected_saved = source.copy()
    expected_saved[source_index] = 999
    saved_path = tmp_path / "edited.nii.gz"
    sequence.save(saved_path)
    saved = nib.load(saved_path)
    np.testing.assert_array_equal(np.asanyarray(saved.dataobj), expected_saved)
    np.testing.assert_allclose(saved.affine, affine)
    assert saved.get_data_dtype() == source.dtype


@pytest.mark.parametrize("image_class", [nib.Nifti1Image, nib.Nifti2Image])
@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
@pytest.mark.parametrize("shape", [(4, 5, 1), (4, 5, 1, 3), (4, 5, 6, 1)])
def test_nifti_singleton_axes_and_temporal_metadata_round_trip(
    tmp_path, image_class, suffix, shape
):
    source = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    affine = np.diag([-2.0, 3.0, 4.0, 1.0])
    affine[:3, 3] = [12, -18, 30]
    image = image_class(source, affine)
    image.header.set_xyzt_units("mm", "msec")
    if len(shape) == 4:
        image.header.set_zooms((2, 3, 4, 37.5))
    image.header["toffset"] = 12.5
    image.header["descrip"] = b"temporal metadata"
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=2)
    image.header.extensions.append(nib.nifti1.Nifti1Extension(6, b"unrelated comment"))
    source_path = tmp_path / ("image" + suffix)
    saved_path = tmp_path / ("edited" + suffix)
    nib.save(image, source_path)

    sequence = Sequence4D.load(source_path)
    assert sequence.data.shape == (*shape[:3], shape[3] if len(shape) == 4 else 1)
    sequence.save(saved_path)
    saved = nib.load(saved_path)
    assert isinstance(saved, image_class)
    assert saved.shape == shape
    assert saved.get_data_dtype() == source.dtype
    np.testing.assert_array_equal(np.asanyarray(saved.dataobj), source)
    for key in ("pixdim", "xyzt_units", "toffset", "descrip", "qform_code", "sform_code"):
        np.testing.assert_array_equal(saved.header[key], image.header[key])
    np.testing.assert_allclose(saved.get_qform(), image.get_qform())
    np.testing.assert_allclose(saved.get_sform(), image.get_sform())
    assert saved.header.extensions[0].get_content() == b"unrelated comment"


@pytest.mark.parametrize("unit,scale", [("meter", 1000), ("mm", 1), ("micron", 0.001), ("unknown", 1)])
def test_nifti_geometry_uses_mm_but_saves_original_units(tmp_path, unit, scale):
    source = np.ones((4, 5, 6, 2), dtype=np.uint8)
    affine_mm = np.diag([2.0, 3.0, 4.0, 1.0])
    affine_mm[:3, 3] = [12, -18, 30]
    affine = affine_mm.copy()
    affine[:3, :] /= scale
    image = nib.Nifti1Image(source, affine)
    image.header.set_xyzt_units(unit, "sec")
    image.header.set_zooms((*np.array([2, 3, 4]) / scale, 0.04))
    path = tmp_path / "source.nii"
    nib.save(image, path)

    sequence = Sequence4D.load(path)
    np.testing.assert_allclose(sequence.spacing_xyz, [2, 3, 4], rtol=1e-6)
    np.testing.assert_allclose(sequence.transform.origin_ras, [12, -18, 30], rtol=1e-6)
    nrrd_path = tmp_path / "labels.nrrd"
    nrrd.write(str(nrrd_path), source, {
        "space": "right-anterior-superior",
        "space directions": np.vstack([affine_mm[:3, :3].T, [np.nan] * 3]),
        "space origin": affine_mm[:3, 3],
        "kinds": ["domain", "domain", "domain", "list"],
    }, index_order="F")
    assert sequence.compatible_with(Sequence4D.load(nrrd_path))

    saved_path = tmp_path / "saved.nii"
    sequence.save(saved_path)
    saved = nib.load(saved_path)
    np.testing.assert_allclose(saved.affine, affine)
    assert saved.header.get_xyzt_units() == (unit, "sec")
    np.testing.assert_allclose(saved.header.get_zooms(), image.header.get_zooms())


def test_nifti_scaling_is_applied_to_all_frames(tmp_path):
    source = np.arange(4 * 5 * 6 * 3, dtype=np.int16).reshape(4, 5, 6, 3)
    affine = np.diag([-2.0, 3.0, 4.0, 1.0])
    image = nib.Nifti1Image(source, affine)
    image.header.set_slope_inter(0.5, -7)
    path = tmp_path / "scaled.nii.gz"
    nib.save(image, path)

    sequence = Sequence4D.load(path)
    np.testing.assert_array_equal(sequence.data, np.flip(source * 0.5 - 7, axis=0))


def test_oblique_nifti_preserves_world_positions(tmp_path):
    affine = np.array([[0, -3, 0.4, 20], [2, 0, 0, -10], [0.2, 0, 4, 30], [0, 0, 0, 1]])
    source = np.arange(3 * 4 * 5 * 2, dtype=np.int16).reshape(3, 4, 5, 2)
    path = tmp_path / "oblique.nii.gz"
    nib.save(nib.Nifti1Image(source, affine), path)
    sequence = Sequence4D.load(path)
    for point in [(0, 0, 0), tuple(n - 1 for n in sequence.shape_xyz)]:
        index = np.unravel_index(int(sequence.data[(*point, 0)]), source.shape)
        expected = affine @ [*index[:3], 1]
        actual = np.array(sequence.transform.origin_ras) + (
            sequence.transform.direction_ras @ (np.array(point) * sequence.spacing_xyz)
        )
        np.testing.assert_allclose(actual, expected[:3], atol=1e-6)


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 6, 2, 3)])
def test_invalid_nifti_dimensions_are_rejected_before_reading_voxels(tmp_path, monkeypatch, shape):
    path = tmp_path / "unsupported.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), np.eye(4)), path)
    def fail_if_read(*args, **kwargs):
        raise AssertionError("voxel data must not be read")
    monkeypatch.setattr(nib.arrayproxy.ArrayProxy, "__array__", fail_if_read)
    with pytest.raises(SequenceFormatError, match="scalar 3D or 4D NIfTI"):
        Sequence4D.load(path)


def test_complex_nifti_is_rejected_before_reading_voxels(tmp_path, monkeypatch):
    path = tmp_path / "complex.nii"
    nib.save(nib.Nifti1Image(np.zeros((4, 5, 6, 2), dtype=np.complex64), np.eye(4)), path)
    def fail_if_read(*args, **kwargs):
        raise AssertionError("voxel data must not be read")
    monkeypatch.setattr(nib.arrayproxy.ArrayProxy, "__array__", fail_if_read)
    with pytest.raises(SequenceFormatError, match="real scalar"):
        Sequence4D.load(path)


@pytest.mark.parametrize("affine", [np.zeros((4, 4)), np.full((4, 4), np.nan), np.eye(3)])
def test_invalid_nifti_affine_has_a_clear_error(affine):
    with pytest.raises(SequenceFormatError, match="finite, invertible"):
        NiftiTransform.from_affine(affine, (4, 5, 6, 2))