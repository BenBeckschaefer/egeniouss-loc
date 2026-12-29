"""Komplette Pipeline: Retrieval -> RoMa + PnP -> Render-and-Compare.

    python scripts/run_pipeline.py --split val --num 40
    python scripts/run_pipeline.py --split test

Schreibt outputs/<split>_pred.csv (Endpose), <split>_pred_stage1.csv und
<split>_pred_stage2.csv (Zwischenstände) sowie <split>_log.csv. Bereits
berechnete Bilder werden übersprungen; --restart beginnt von vorn.
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from egeniouss_loc.data import load_camera, load_image, load_poses, save_poses
from egeniouss_loc.localize import Localizer, Matcher
from egeniouss_loc.retrieval import CosPlace, build_database, retrieve
from egeniouss_loc.scene import Scene

STAGES = ("stage1", "stage2", "final")


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--num", type=int, help="nur so viele, gleichmäßig verteilte Bilder")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("configs/paths.yaml").read_text())
    query_dir, out = Path(cfg["query_dir"]), Path(cfg["outputs"])
    device = pick_device()
    camera = load_camera(cfg["camera_params"])
    # Nur die Position verwenden: die Android-Orientierung ist laut Benchmark unbrauchbar.
    gnss = {n: T[:2, 3] for n, T in load_poses(query_dir / f"{args.split}_android_poses.csv").items()}
    names = list(gnss)
    if args.num and args.num < len(names):
        names = [names[i] for i in np.linspace(0, len(names) - 1, args.num).round().astype(int)]

    files = {"stage1": out / f"{args.split}_pred_stage1.csv",
             "stage2": out / f"{args.split}_pred_stage2.csv",
             "final": out / f"{args.split}_pred.csv"}
    log_path = out / f"{args.split}_log.csv"
    results = {s: {} for s in STAGES}
    if args.restart:
        log_path.unlink(missing_ok=True)
    elif all(f.exists() for f in files.values()):
        results = {s: load_poses(f) for s, f in files.items()}
    todo = [n for n in names if n not in results["final"]]
    print(f"{len(todo)} von {len(names)} Bildern offen, Gerät: {device}", flush=True)

    scene = Scene(cfg["mesh_dir"])
    cosplace = CosPlace(device)
    cache = out / "cache" / f"db_{args.split}.npz"
    if cache.exists():
        db = np.load(cache)
        db_poses, db_desc = db["poses"], db["descriptors"]
    else:
        start = time.time()
        db_poses, db_desc = build_database(scene, camera.K, cosplace, np.stack(list(gnss.values())))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, poses=db_poses, descriptors=db_desc)
        print(f"Datenbank: {len(db_poses)} Ansichten in {time.time() - start:.0f} s", flush=True)

    localizer = Localizer(scene, camera.K, Matcher(device))
    for i, name in enumerate(todo):
        start = time.time()
        query = camera.undistort(load_image(query_dir / args.split / name))
        small = cv2.resize(query, CosPlace.SIZE, interpolation=cv2.INTER_AREA)
        top = retrieve(cosplace([small])[0], gnss[name], db_poses, db_desc, top_k=args.top_k)
        if len(top) == 0:
            raise RuntimeError(f"{name}: keine Datenbank-Ansicht im GNSS-Umkreis")
        candidates = db_poses[top]
        T1, inliers1 = localizer.coarse(query, candidates, gnss[name])
        T2, inliers2, accepted = localizer.refine(query, T1, gnss[name])

        for stage, T in zip(STAGES, (candidates[0], T1, T2)):
            results[stage][name] = T
            save_poses(files[stage], results[stage])
        new_log = not log_path.exists()
        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_log:
                writer.writerow(["image", "inliers_coarse", "inliers_refine", "refine_accepted"])
            writer.writerow([name, inliers1, inliers2, accepted])
        print(f"[{i + 1}/{len(todo)}] {name}  Inlier {inliers1} -> {inliers2}  "
              f"verfeinert: {accepted}  {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
