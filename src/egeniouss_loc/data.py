"""Laden von Kameraparametern, Posen und Query-Bildern.

Konventionen im ganzen Paket:
  * Kameraachsen wie OpenCV: x rechts, y unten, z in Blickrichtung.
  * "Lokal" = UTM 32N minus UTM_OFFSET.
  * T_wc = camera-to-world. Die Translation ist also die Kameraposition.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# UTM-Werte um 5,8 Mio. haben in float32 nur ~0,5 m Auflösung, daher der Offset.
UTM_OFFSET = np.array([603500.0, 5792280.0, 0.0], dtype=np.float64)

WIDTH, HEIGHT = 960, 1280
SENSOR_WIDTH_MM = 25.399968

# Die Benchmark-Dateien nutzen camera-to-world mit OpenGL-Achsen (y oben, z nach
# hinten). Rechts multipliziert dreht das die Kameraachsen; es ist selbstinvers.
_GL_CV = np.diag([1.0, -1.0, -1.0])


@dataclass
class Camera:
    K: np.ndarray     # 3x3, in Pixeln
    dist: np.ndarray  # OpenCV-Reihenfolge: k1 k2 p1 p2 k3

    def undistort(self, image):
        """Entzerrt ein Foto, sodass es exakt dem Lochkameramodell K folgt."""
        return cv2.undistort(image, self.K, self.dist)


def load_camera(path):
    p = {}
    for line in Path(path).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            key, value = line.split()
            p[key] = float(value)
    px_per_mm = WIDTH / SENSOR_WIDTH_MM
    f = p["F"] * px_per_mm
    K = np.array([[f, 0, p["Px"] * px_per_mm],
                  [0, f, p["Py"] * px_per_mm],
                  [0, 0, 1]])
    return Camera(K, np.array([p["K1"], p["K2"], p["T1"], p["T2"], p["K3"]]))


def load_poses(path):
    """Liest `name qw qx qy qz X Y Z` als {name: T_wc} (OpenCV-Achsen, lokal)."""
    poses = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, *values = line.split()
        qw, qx, qy, qz, x, y, z = map(float, values[:7])
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix() @ _GL_CV
        T[:3, 3] = np.array([x, y, z]) - UTM_OFFSET
        poses[name] = T
    return poses


def save_poses(path, poses):
    """Schreibt {name: T_wc} im Benchmark-Format, Gegenstück zu load_poses."""
    lines = ["# IMAGE_NAME qw qx qy qz UTMx UTMy alt"]
    for name, T in poses.items():
        qx, qy, qz, qw = Rotation.from_matrix(T[:3, :3] @ _GL_CV).as_quat()
        x, y, z = T[:3, 3] + UTM_OFFSET
        lines.append(f"{name} {qw:.12f} {qx:.12f} {qy:.12f} {qz:.12f} {x:.6f} {y:.6f} {z:.6f}")
    Path(path).write_text("\n".join(lines) + "\n")


def load_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
