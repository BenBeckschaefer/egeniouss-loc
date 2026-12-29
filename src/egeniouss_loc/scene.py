"""Texturiertes Stadt-Mesh laden und per Raycasting rendern (ohne OpenGL)."""

from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from .data import HEIGHT, UTM_OFFSET, WIDTH, load_image


def _load_tile(obj_path, cache_dir):
    """Liefert (Vertices lokal float32, Dreiecke, UV je Dreiecksecke)."""
    cache = cache_dir / f"{obj_path.stem}.npz"
    if cache.exists():
        z = np.load(cache)
        if np.array_equal(z["offset"], UTM_OFFSET):
            return z["v"], z["f"], z["uv"]
    mesh = o3d.io.read_triangle_mesh(str(obj_path))
    # Offset in float64 abziehen und erst danach auf float32 gehen.
    v = (np.asarray(mesh.vertices) - UTM_OFFSET).astype(np.float32)
    f = np.asarray(mesh.triangles).astype(np.uint32)
    uv = np.asarray(mesh.triangle_uvs).astype(np.float32).reshape(-1, 3, 2)
    if len(uv) != len(f):
        raise ValueError(f"{obj_path.name}: {len(f)} Dreiecke, aber {len(uv)} UV-Sätze")
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, v=v, f=f, uv=uv, offset=UTM_OFFSET)
    return v, f, uv


class Scene:
    def __init__(self, mesh_dir, cache_dir="outputs/cache/mesh"):
        self.raycaster = o3d.t.geometry.RaycastingScene()
        self.uvs, self.textures = [], []
        paths = sorted(Path(mesh_dir).glob("*.obj"))
        if not paths:
            raise FileNotFoundError(f"Keine .obj-Dateien in {mesh_dir}")
        for path in paths:
            v, f, uv = _load_tile(path, Path(cache_dir))
            # geometry_id wird fortlaufend vergeben und ist damit der Listenindex.
            self.raycaster.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(f))
            self.uvs.append(uv)
            self.textures.append(load_image(path.with_name(f"{path.stem}_00000_Diffuse.jpg")))

    def cast(self, origins, directions):
        """Trefferdistanz je Strahl (inf = kein Treffer)."""
        rays = np.concatenate([origins, directions], -1).astype(np.float32)
        return self.raycaster.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()

    def render(self, T_wc, K, width=WIDTH, height=HEIGHT):
        """Rendert aus einer camera-to-world-Pose (OpenCV-Achsen, lokal).

        Returns: rgb (uint8) und depth (float32, z-Tiefe in Metern, 0 = kein Treffer).
        """
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        # Strahlen mit z = 1 im Kamerasystem: t_hit ist dann direkt die z-Tiefe.
        dirs = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1],
                         np.ones_like(u, dtype=float)], -1) @ T_wc[:3, :3].T
        origins = np.broadcast_to(T_wc[:3, 3], dirs.shape)
        rays = np.concatenate([origins, dirs], -1).astype(np.float32)
        hit = self.raycaster.cast_rays(o3d.core.Tensor(rays))

        depth = hit["t_hit"].numpy().copy()
        valid = np.isfinite(depth)
        depth[~valid] = 0
        return self._shade(hit, valid), depth

    def _shade(self, hit, valid):
        rgb = np.zeros((*valid.shape, 3), np.uint8)
        geometry = hit["geometry_ids"].numpy()
        primitive = hit["primitive_ids"].numpy()
        bary = hit["primitive_uvs"].numpy()
        for g in np.unique(geometry[valid]):
            mask = valid & (geometry == g)
            corners = self.uvs[g][primitive[mask]]
            b1, b2 = bary[mask].T
            weights = np.stack([1 - b1 - b2, b1, b2], -1)
            uv = (corners * weights[..., None]).sum(1)
            texture = self.textures[g]
            h, w = texture.shape[:2]
            # OBJ zählt v von unten, Bilder zählen Zeilen von oben.
            x = (uv[:, 0] * w - 0.5).astype(np.float32)
            y = ((1 - uv[:, 1]) * h - 0.5).astype(np.float32)
            # remap erlaubt höchstens 32767 Zeilen, daher blockweise.
            colors = [cv2.remap(texture, x[i:i + 30000, None], y[i:i + 30000, None],
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
                      for i in range(0, len(x), 30000)]
            rgb[mask] = np.concatenate(colors)
        return rgb
