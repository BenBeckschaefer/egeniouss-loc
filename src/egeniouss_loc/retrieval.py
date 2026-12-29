"""Stufe 1: synthetische Ansichten um die GNSS-Positionen und Suche mit CosPlace."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from .data import HEIGHT, WIDTH

CAMERA_HEIGHT = 1.5     # Meter über Boden
MIN_CLEARANCE = 0.6     # Mindestabstand zu Mesh-Flächen rundherum
MIN_MEDIAN_DEPTH = 3.0  # Ansichten, die nur Baumkrone oder Wand zeigen, fliegen raus


def look_pose(position, heading_deg, pitch_deg=5.0):
    """camera-to-world-Pose. heading: 0 = Osten, gegen den Uhrzeigersinn; pitch > 0 = nach oben."""
    h, p = np.radians([heading_deg, pitch_deg])
    forward = np.array([np.cos(h) * np.cos(p), np.sin(h) * np.cos(p), np.sin(p)])
    right = np.array([np.sin(h), -np.cos(h), 0.0])
    T = np.eye(4)
    T[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
    T[:3, 3] = position
    return T


def ground_height(scene, xy, search_radius=8.0):
    """Bodenhöhe je Punkt, NaN wo kein Boden zu finden ist.

    Der Strahl kommt von UNTEN: von oben träfe er zuerst Baumkronen. Liegt der
    Treffer deutlich über der Umgebung (z. B. Dach eines Gebäudes), ist es kein Boden.
    """
    def first_hit_from_below(points):
        origins = np.c_[points, np.zeros(len(points))]
        z = scene.cast(origins, np.tile([0.0, 0.0, 1.0], (len(points), 1)))
        return np.where(np.isfinite(z), z, np.nan)

    z = first_hit_from_below(xy)
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], -1)
    offsets = np.concatenate([ring * search_radius, ring * search_radius / 2])
    around = first_hit_from_below((xy[:, None] + offsets).reshape(-1, 2)).reshape(len(xy), -1)
    around = np.where(np.isfinite(around), around, np.inf)
    reference = np.percentile(around, 25, axis=1, method="lower")
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(z - reference) < 1.0, z, np.nan)


def sample_positions(scene, gnss_xy, radius, spacing):
    """Rasterpunkte in Augenhöhe, höchstens `radius` von einer GNSS-Position entfernt."""
    lo, hi = gnss_xy.min(0) - radius, gnss_xy.max(0) + radius
    grid = np.stack(np.meshgrid(np.arange(lo[0], hi[0], spacing),
                                np.arange(lo[1], hi[1], spacing)), -1).reshape(-1, 2)
    grid = grid[cKDTree(gnss_xy).query(grid)[0] <= radius]
    z = ground_height(scene, grid)
    points = np.c_[grid, z + CAMERA_HEIGHT][np.isfinite(z)]

    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles), np.zeros(12)], -1)
    dist = scene.cast(np.repeat(points, 12, 0), np.tile(ring, (len(points), 1))).reshape(-1, 12)
    return points[dist.min(1) > MIN_CLEARANCE]


class CosPlace:
    SIZE = (384, 512)  # Breite, Höhe

    def __init__(self, device):
        self.device = device
        self.model = torch.hub.load("gmberton/cosplace:main", "get_trained_model",
                                    backbone="ResNet50", fc_output_dim=2048,
                                    trust_repo=True).eval().to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, images):
        x = torch.from_numpy(np.stack(images)).to(self.device).permute(0, 3, 1, 2).float() / 255
        return self.model((x - self.mean) / self.std).cpu().numpy()


def build_database(scene, K, cosplace, gnss_xy, radius=12.0, spacing=4.0, headings=8, batch=16):
    """Returns: Posen (N, 4, 4) und normierte Deskriptoren (N, 2048)."""
    width, height = CosPlace.SIZE
    K_small = np.diag([width / WIDTH, height / HEIGHT, 1.0]) @ K
    poses, descriptors, images = [], [], []

    def flush():
        if images:
            descriptors.append(cosplace(images))
            images.clear()

    for position in sample_positions(scene, gnss_xy, radius, spacing):
        for heading in np.arange(headings) * 360 / headings:
            T = look_pose(position, heading)
            rgb, depth = scene.render(T, K_small, width, height)
            # Himmel (0) zählt als weit weg.
            if np.median(np.where(depth > 0, depth, np.inf)) < MIN_MEDIAN_DEPTH:
                continue
            poses.append(T)
            images.append(rgb)
            if len(images) == batch:
                flush()
    flush()
    return np.stack(poses), np.concatenate(descriptors)


def retrieve(descriptor, gnss_xy, db_poses, db_descriptors, radius=12.0, top_k=5):
    """Erst räumlich filtern, dann nach visueller Ähnlichkeit sortieren."""
    near = np.flatnonzero(np.linalg.norm(db_poses[:, :2, 3] - gnss_xy, axis=1) <= radius)
    return near[np.argsort(-(db_descriptors[near] @ descriptor))[:top_k]]
