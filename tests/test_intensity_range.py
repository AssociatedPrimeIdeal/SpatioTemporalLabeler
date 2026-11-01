import numpy as np
import pytest

from spatiotemporal_labeler.tools import finite_intensity_range


@pytest.mark.parametrize("layout", ("C", "F", "flipped", "transposed"))
def test_finite_range_reads_all_chunks_and_array_layouts(layout):
    data = np.ones((101, 100, 101, 2), dtype=np.float64)
    data.flat[1] = -13.0
    data.flat[-1] = 125.0
    data.flat[3:8:2] = [np.nan, np.inf, -np.inf]
    if layout == "F":
        data = np.asfortranarray(data)
    elif layout == "flipped":
        data = data[::-1, :, ::-1, :]
    elif layout == "transposed":
        data = data.transpose(2, 0, 3, 1)

    assert finite_intensity_range(data) == (-13.0, 125.0)


def test_finite_range_supports_integer_and_constant_images():
    data = np.asarray([-32768, 0, 32767], dtype=np.int16)
    assert finite_intensity_range(data) == (-32768.0, 32767.0)
    assert finite_intensity_range(np.full((2, 3), -2.5)) == (-2.5, -2.5)


@pytest.mark.parametrize("data", (np.array([]), np.array([np.nan, np.inf, -np.inf])))
def test_finite_range_rejects_images_without_finite_values(data):
    with pytest.raises(ValueError, match="no finite intensity values"):
        finite_intensity_range(data)
