"""Rendert das Mesh aus GT-Posen und prüft, ob es auf den echten Fotos liegt.

Aufruf vom Repo-Root:  python scripts/check_gt_alignment.py --num 12

Pro Bild entsteht outputs/gt_alignment/<name>: Foto | Rendering | Kanten-Overlay
(Foto in Grau, Rendering-Kanten in Rot). Zusätzlich wird gesucht, um wie viele
Pixel man das Rendering verschieben müsste, damit die Kanten am besten passen.
Aussagekräftig ist das nur bei Korrelation > ca. 0.2; darunter verdecken meist
Baumkronen im Mesh die Sicht.

Gemessen: typisch dx = +9 bis +24 px, dy nahe 0. Das passt zu einem seitlichen
Versatz zwischen GT und Mesh von ca. 0,3-0,45 m, Ursache noch ungeklärt.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from egeniouss_loc.data import load_camera, load_image, load_poses
from egeniouss_loc.scene import Scene

MAX_SHIFT = 60  # Suchbereich in Pixeln


def edges(rgb):
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 3).astype(np.float32)
    magnitude = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return np.minimum(magnitude, np.percentile(magnitude, 95))


def best_shift(photo, render):
    """Verschiebung (dx, dy) mit maximaler Kantenkorrelation und deren Wert."""
    m = MAX_SHIFT
    score = cv2.matchTemplate(edges(photo), edges(render)[m:-m, m:-m], cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(score)
    return x - m, y - m, peak


def overlay(photo, render):
    out = cv2.cvtColor(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    lines = cv2.Canny(cv2.GaussianBlur(render, (0, 0), 2), 40, 100)
    out[cv2.dilate(lines, np.ones((2, 2), np.uint8)) > 0] = (255, 0, 0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num", type=int, default=12, help="Anzahl gleichmäßig verteilter Bilder")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("configs/paths.yaml").read_text())
    query_dir = Path(cfg["query_dir"])
    out_dir = Path(cfg["outputs"]) / "gt_alignment"
    out_dir.mkdir(parents=True, exist_ok=True)

    camera = load_camera(cfg["camera_params"])
    poses = load_poses(query_dir / "val_gt_poses.txt")
    scene = Scene(cfg["mesh_dir"])

    names = list(poses)
    shifts = []
    for i in np.linspace(0, len(names) - 1, args.num).round().astype(int):
        name = names[i]
        photo = camera.undistort(load_image(query_dir / "val" / name))
        render, depth = scene.render(poses[name], camera.K)
        dx, dy, score = best_shift(photo, render)
        shifts.append((dx, dy))
        print(f"{name}  Verschiebung ({dx:+3d}, {dy:+3d}) px  Korrelation {score:.2f}  "
              f"Median-Tiefe {np.median(depth[depth > 0]):.1f} m")
        panel = np.hstack([photo, render, overlay(photo, render)])
        cv2.imwrite(str(out_dir / name), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    print("Median-Verschiebung:", np.median(shifts, axis=0), "px, Bilder in", out_dir)


if __name__ == "__main__":
    main()
