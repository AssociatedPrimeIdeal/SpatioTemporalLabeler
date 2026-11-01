import numpy as np
import pytest
from vtkmodules.util.numpy_support import vtk_to_numpy

from spatiotemporal_labeler.ui import viewer_3d
from spatiotemporal_labeler.ui.render_settings import RenderSettings


@pytest.mark.parametrize("layout", ["C", "F", "flipped"])
@pytest.mark.parametrize("detail,smoothing", [("performance", 0), ("balanced", 8)])
def test_shared_label_bounds_preserve_points_cells_and_normals(layout, detail, smoothing):
    frame = np.zeros((22, 19, 17), np.int16)
    frame[:5, 4:12, 3:9] = 2
    frame[13:18, 3:8, 9:] = 17
    frame[13:18, 5:7, 11:13] = 0
    if layout == "F":
        frame = np.asfortranarray(frame)
    elif layout == "flipped":
        frame = frame[::-1, :, ::-1]
    direction = np.array([[1, .2, 0], [0, 1, .1], [0, 0, 1]])
    state = viewer_3d.SurfaceState(frame, (.8, 1.5, 2.3), (10., -20., 5.),
                                   direction, "frame", "scene", None)
    settings = RenderSettings(detail=detail, smoothing=smoothing)
    values = frozenset([2, 17, 99])
    actual = viewer_3d._build_surface_meshes(state, values, settings)
    for value in values:
        expected = viewer_3d._label_surface(frame, value, state.spacing, state.origin,
                                           direction, settings)
        assert actual[value].GetNumberOfPoints() == expected.GetNumberOfPoints()
        if not expected.GetNumberOfPoints():
            continue
        for a, b in (
            (actual[value].GetPoints().GetData(), expected.GetPoints().GetData()),
            (actual[value].GetPolys().GetData(), expected.GetPolys().GetData()),
            (actual[value].GetPointData().GetNormals(), expected.GetPointData().GetNormals()),
        ):
            np.testing.assert_array_equal(vtk_to_numpy(a), vtk_to_numpy(b))


def test_sparse_large_label_ids_do_not_allocate_unbounded_find_objects(monkeypatch):
    frame = np.zeros((5, 6, 7), np.int32)
    frame[:2] = 1
    frame[3:] = 1_000_000_000
    def fail(*args, **kwargs):
        raise AssertionError("Large label values require the bounded fallback")
    monkeypatch.setattr(viewer_3d.ndimage, "find_objects", fail)
    state = viewer_3d.SurfaceState(frame, (1., 1., 1.), (0., 0., 0.),
                                   np.eye(3), "frame", "scene", None)
    meshes = viewer_3d._build_surface_meshes(state, frozenset([1, 1_000_000_000]), RenderSettings())
    assert all(mesh.GetNumberOfPoints() > 0 for mesh in meshes.values())
