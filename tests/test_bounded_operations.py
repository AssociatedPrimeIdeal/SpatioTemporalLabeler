import numpy as np
import pytest

from spatiotemporal_labeler.tools import morphology, interpolation


def full_extent(selection, margin=0):
    return tuple(slice(0, size) for size in selection.shape)


@pytest.mark.parametrize("operation", morphology.MORPHOLOGY_OPERATIONS)
@pytest.mark.parametrize("shape", [(31, 27, 23), (31, 27, 1)])
@pytest.mark.parametrize("touch_edge", [False, True])
def test_cropped_morphology_matches_full_grid(operation, shape, touch_edge, monkeypatch):
    rng = np.random.default_rng(82)
    source = np.zeros(shape, np.int16)
    start = 0 if touch_edge else 6
    source[start:start + 13, 5:20, :] = 1
    source[start + 4:start + 9, 9:16, :] = 0
    source[start + 2:start + 6, 12:19, :] = 2
    source[rng.random(shape) < .001] = 3
    original = source.copy()
    kwargs = dict(spacing_xyz=(.7, 1.6, 3.2), radius_mm=2.4,
                  connectivity=2, minimum_volume_mm3=30)
    actual = morphology.apply_label_morphology(source, operation, [1, 2, 3], **kwargs)
    monkeypatch.setattr(morphology, "foreground_slices", full_extent)
    expected = morphology.apply_label_morphology(source, operation, [1, 2, 3], **kwargs)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(source, original)


@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("touch_edge", [False, True])
def test_cropped_interpolation_matches_full_grid_and_preserves_barriers(wrap, touch_edge, monkeypatch):
    source = np.zeros((35, 29, 21, 7), np.int16)
    start = 0 if touch_edge else 8
    for t in (0, 3, 6):
        source[start:start + 8, 7:15, 0:8, t] = 1
        source[start + 8:start + 13, 7 + t:12 + t, 3:9, t] = 2
    source[start:start + 4, 9:11, 3:5, 1:3] = 9
    # Intermediate selected labels outside both endpoints must still be cleared.
    source[26:28, 22:24, 15:17, 2] = 1
    original = source.copy()
    kwargs = dict(spacing_xyz=(.7, 1.6, 3.2), wrap=wrap)
    actual = interpolation.interpolate_label_keyframes(source, [0, 3, 6], [1, 2], **kwargs)
    monkeypatch.setattr(interpolation, "foreground_slices", full_extent)
    expected = interpolation.interpolate_label_keyframes(source, [0, 3, 6], [1, 2], **kwargs)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(source, original)


def test_sparse_interpolation_bounds_distance_work(monkeypatch):
    source = np.zeros((90, 80, 70, 3), np.uint8)
    source[20:30, 25:35, 30:40, (0, 2)] = 1
    shapes = []
    distance = interpolation._signed_distance
    def record(selection, spacing):
        shapes.append(selection.shape)
        return distance(selection, spacing)
    monkeypatch.setattr(interpolation, "_signed_distance", record)
    actual = interpolation.interpolate_label_keyframes(source, [0, 2], [1], wrap=False)
    assert shapes == [(12, 12, 12), (12, 12, 12)]
    np.testing.assert_array_equal(actual[..., 1], source[..., 0])
