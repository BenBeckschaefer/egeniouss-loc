"""Stufe 2 und 3: RoMa-Matching, 2D-3D-Lifting, PnP und Render-and-Compare."""

import numpy as np
import poselib
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from .data import HEIGHT, WIDTH

MAX_DEPTH = 100.0


class Matcher:
    """RoMa. Liefert Pixelpaare (Query, Rendering), beide in voller Auflösung."""

    def __init__(self, device, min_certainty=0.5):
        from romatch import roma_outdoor
        self.min_certainty = min_certainty
        self.model = roma_outdoor(device=device, coarse_res=(560, 420), upsample_res=(864, 648),
                                  symmetric=False, use_custom_corr=False)

    def __call__(self, query, render, num, fine=False):
        # Die zweite, höher aufgelöste Stufe lohnt nur für die Verfeinerung.
        self.model.upsample_preds = fine
        warp, certainty = self.model.match(Image.fromarray(query), Image.fromarray(render))
        warp = warp.reshape(-1, 4).float().cpu().numpy()
        certainty = certainty.reshape(-1).float().cpu().numpy()
        index = np.flatnonzero(certainty > self.min_certainty)
        if len(index) > num:
            index = np.random.default_rng(0).choice(index, num, replace=False)
        # RoMa: -1..1 über Bildkanten. Bei uns liegt die Mitte von Pixel i bei i.
        pixels = (warp[index] + 1) / 2 * [WIDTH, HEIGHT, WIDTH, HEIGHT] - 0.5
        return pixels[:, :2], pixels[:, 2:]


def lift(pixels, depth, K, T_wc):
    """Render-Pixel mit Tiefe in Weltpunkte umrechnen. Returns: Punkte und Gültigkeitsmaske."""
    u = np.clip(pixels[:, 0].round().astype(int), 0, WIDTH - 1)
    v = np.clip(pixels[:, 1].round().astype(int), 0, HEIGHT - 1)
    d = depth[v, u]
    rays = np.c_[(pixels - K[:2, 2]) / [K[0, 0], K[1, 1]], np.ones(len(pixels))]
    points = (rays * d[:, None]) @ T_wc[:3, :3].T + T_wc[:3, 3]
    return points, (d > 0) & (d < MAX_DEPTH)


def solve_pnp(pixels, points, K, max_error):
    """Returns: T_wc oder None, Anzahl Inlier."""
    if len(pixels) < 12:
        return None, 0
    camera = {"model": "PINHOLE", "width": WIDTH, "height": HEIGHT,
              "params": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]}
    pose, info = poselib.estimate_absolute_pose(
        pixels, points, camera, {"max_reproj_error": max_error, "max_iterations": 20000}, {})
    if info["num_inliers"] < 12:
        return None, 0
    T = np.eye(4)
    T[:3, :3] = pose.R.T
    T[:3, 3] = -pose.R.T @ pose.t
    return T, int(info["num_inliers"])


def pose_difference(A, B):
    """Abstand in Metern und Winkel in Grad."""
    angle = np.degrees(Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude())
    return np.linalg.norm(A[:3, 3] - B[:3, 3]), angle


class Localizer:
    def __init__(self, scene, K, matcher, max_gnss_distance=15.0):
        self.scene, self.K, self.matcher = scene, K, matcher
        self.max_gnss_distance = max_gnss_distance

    def _correspondences(self, query, T, num, fine=False):
        render, depth = self.scene.render(T, self.K)
        q, r = self.matcher(query, render, num, fine)
        points, valid = lift(r, depth, self.K, T)
        return q[valid], points[valid]

    def _plausible(self, T, gnss_xy):
        return T is not None and np.linalg.norm(T[:2, 3] - gnss_xy) <= self.max_gnss_distance

    def coarse(self, query, candidates, gnss_xy, num=2000):
        """T1 aus den Matches aller Kandidaten. Ohne plausible Lösung: bester Kandidat."""
        pairs = [self._correspondences(query, T, num) for T in candidates]
        T, inliers = solve_pnp(np.concatenate([p[0] for p in pairs]),
                               np.concatenate([p[1] for p in pairs]), self.K, 8.0)
        if self._plausible(T, gnss_xy):
            return T, inliers
        return candidates[0], 0

    def refine(self, query, T1, gnss_xy, num=5000, min_inliers=100):
        """T2 aus einem Rendering an T1. Returns: T1, falls T2 nicht vertrauenswürdig ist."""
        T2, inliers = solve_pnp(*self._correspondences(query, T1, num, fine=True), self.K, 4.0)
        if inliers >= min_inliers and self._plausible(T2, gnss_xy):
            distance, angle = pose_difference(T1, T2)
            if distance < 5.0 and angle < 15.0:
                return T2, inliers, True
        return T1, inliers, False
