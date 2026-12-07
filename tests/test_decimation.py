import numpy as np
import pytest
import trimesh

from mesh_processing import decimate_mesh
from mesh_processing import decimation


@pytest.fixture
def sphere():
    return trimesh.creation.icosphere(subdivisions=2)


def test_native_qem_reduces_mesh_and_reports_deviation(sphere):
    original_vertices = sphere.vertices.copy()
    original_faces = sphere.faces.copy()

    result = decimate_mesh(sphere, 160, max_deviation_fraction=0.03)

    assert 0 < len(result.mesh.faces) <= 160
    assert result.mesh.is_watertight
    assert result.mesh.is_winding_consistent
    assert result.mesh.euler_number == sphere.euler_number
    assert result.metrics.input_triangles == len(original_faces)
    assert result.metrics.output_triangles == len(result.mesh.faces)
    assert result.metrics.reduction_fraction == 1 - len(result.mesh.faces) / len(original_faces)
    assert 0 < result.metrics.sampled_rms_deviation <= result.metrics.sampled_max_deviation
    directional_max = max(
        result.metrics.input_to_output_max_deviation,
        result.metrics.output_to_input_max_deviation,
    )
    assert result.metrics.sampled_max_deviation == directional_max
    assert result.metrics.sampled_max_deviation_fraction <= 0.03
    assert result.metrics.elapsed_ms > 0
    np.testing.assert_array_equal(sphere.vertices, original_vertices)
    np.testing.assert_array_equal(sphere.faces, original_faces)


def test_textured_mesh_is_preserved_for_noop_and_rejected_for_reduction(sphere):
    sphere.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(sphere.vertices), 2)),
        material=trimesh.visual.material.SimpleMaterial(),
    )
    result = decimate_mesh(sphere, len(sphere.faces) + 1)
    assert result.mesh is sphere
    assert result.metrics.reduction_fraction == 0
    assert result.metrics.sampled_max_deviation == 0
    with pytest.raises(ValueError, match="before assigning UVs"):
        decimate_mesh(sphere, 160)


@pytest.mark.parametrize("target", [0, 1.5, True, 500_001])
def test_invalid_target_is_rejected(sphere, target):
    with pytest.raises(ValueError, match="Target must be"):
        decimate_mesh(sphere, target)


def test_input_limit_is_checked_before_noop(sphere, monkeypatch):
    monkeypatch.setattr(decimation, "MAX_TRIANGLES", 319)
    with pytest.raises(ValueError, match="decimation limits"):
        decimate_mesh(sphere, 319)


@pytest.mark.parametrize("defect", ["index", "degenerate", "nonfinite"])
def test_invalid_geometry_is_rejected(sphere, defect):
    if defect == "index":
        sphere.faces[0, 0] = len(sphere.vertices)
    elif defect == "degenerate":
        sphere.faces[0, 0] = sphere.faces[0, 1]
    else:
        sphere.vertices[0, 0] = np.nan
    with pytest.raises(ValueError, match="geometry|degenerate"):
        decimate_mesh(sphere, 160)


def test_rejects_native_result_over_budget(sphere, monkeypatch):
    monkeypatch.setattr(decimation, "_simplify", lambda vertices, faces, target: (vertices, faces))
    with pytest.raises(ValueError, match="triangle budget"):
        decimate_mesh(sphere, 160)


def test_rejects_native_result_with_invalid_indices(sphere, monkeypatch):
    def invalid_mesh(vertices, faces, target):
        bad_faces = faces[:target].copy()
        bad_faces[0, 0] = len(vertices)
        return vertices, bad_faces

    monkeypatch.setattr(decimation, "_simplify", invalid_mesh)
    with pytest.raises(ValueError, match="Mesh geometry is invalid"):
        decimate_mesh(sphere, 160)


def test_deviation_detects_missing_surface(monkeypatch):
    square = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )
    monkeypatch.setattr(
        decimation, "_simplify", lambda vertices, faces, target: (vertices, faces[:target])
    )
    with pytest.raises(ValueError, match="Sampled geometric deviation"):
        decimate_mesh(square, 1)


def test_surface_distance_uses_triangle_interior():
    triangle = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
    samples = np.array([[0.25, 0.25, 1.], [0.25, 0.25, 0.]])
    np.testing.assert_allclose(decimation._surface_distances(samples, triangle), [1., 0.])


def test_spatial_pruning_matches_exhaustive_triangle_search():
    rng = np.random.default_rng(3)
    origins = rng.random((193, 1, 3))
    triangles = origins + rng.uniform(-0.02, 0.02, (193, 3, 3))
    triangles[-1] = [[0, 0, 0], [1, 0, 0], [1, 1, 0]]
    samples = np.vstack((rng.random((20, 3)), [0.9, 0.1, 0.001]))

    expected = []
    for point in samples:
        closest = trimesh.triangles.closest_point(
            triangles, np.broadcast_to(point, (len(triangles), 3))
        )
        expected.append(np.linalg.norm(closest - point, axis=1).min())
    np.testing.assert_allclose(decimation._surface_distances(samples, triangles), expected)
