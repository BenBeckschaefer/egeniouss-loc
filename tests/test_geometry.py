"""Geometrie-Tests ohne Datensatz und ohne Modellgewichte."""

import numpy as np

from egeniouss_loc.data import HEIGHT, UTM_OFFSET, WIDTH, load_poses, save_poses
from egeniouss_loc.localize import lift, pose_difference, solve_pnp
from egeniouss_loc.retrieval import look_pose, retrieve

K = np.array([[1040.0, 0, 480], [0, 1040, 635], [0, 0, 1]])


def test_look_pose_axes():
    T = look_pose([0, 0, 0], heading_deg=90, pitch_deg=0)  # Blick nach Norden
    np.testing.assert_allclose(T[:3, 0], [1, 0, 0], atol=1e-12)   # rechts = Osten
    np.testing.assert_allclose(T[:3, 1], [0, 0, -1], atol=1e-12)  # Bild-unten = unten
    np.testing.assert_allclose(T[:3, 2], [0, 1, 0], atol=1e-12)
    assert look_pose([0, 0, 0], 90, 5)[2, 2] > 0  # positiver Pitch schaut nach oben


def test_pose_file_roundtrip(tmp_path):
    T = look_pose([123.456, 78.9, 75.0], 200)
    save_poses(tmp_path / "p.csv", {"a.jpg": T})
    np.testing.assert_allclose(load_poses(tmp_path / "p.csv")["a.jpg"], T, atol=1e-5)
    x, y, z = map(float, (tmp_path / "p.csv").read_text().split()[-3:])
    np.testing.assert_allclose([x, y, z], T[:3, 3] + UTM_OFFSET, atol=1e-5)


def test_lift_and_pnp_recover_query_pose():
    rng = np.random.default_rng(0)
    T_render = look_pose([10, 20, 75], 180)
    T_query = look_pose([11.5, 19, 75.3], 187, 3)
    depth = rng.uniform(5, 40, (HEIGHT, WIDTH)).astype(np.float32)
    depth[:100] = 0  # Himmel
    pixels = np.c_[rng.integers(0, WIDTH, 3000), rng.integers(0, HEIGHT, 3000)].astype(float)
    points, valid = lift(pixels, depth, K, T_render)
    assert not valid[pixels[:, 1] < 100].any()

    cam = (points - T_query[:3, 3]) @ T_query[:3, :3]
    projected = cam[:, :2] / cam[:, 2:] * 1040 + K[:2, 2]
    valid &= cam[:, 2] > 1
    outliers = rng.random(len(points)) < 0.4
    projected[outliers] = rng.uniform(0, WIDTH, (outliers.sum(), 2))
    T, inliers = solve_pnp(projected[valid], points[valid], K, 4.0)
    distance, angle = pose_difference(T, T_query)
    assert inliers > 100 and distance < 0.01 and angle < 0.01


def test_solve_pnp_rejects_too_few_points():
    assert solve_pnp(np.zeros((3, 2)), np.zeros((3, 3)), K, 4.0) == (None, 0)


def test_retrieve_filters_by_distance_before_similarity():
    poses = np.stack([look_pose([x, 0, 0], 0) for x in (0, 5, 100)])
    descriptors = np.array([[0.1, 0], [0.5, 0], [1.0, 0]])
    index = retrieve(np.array([1.0, 0]), np.zeros(2), poses, descriptors, radius=12)
    assert index.tolist() == [1, 0]
