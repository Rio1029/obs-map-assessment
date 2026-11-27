#!/usr/bin/env python3
"""GT class label per pixel, by ray-casting Replica's mesh_semantic.ply along the scene's GT poses.

Writes into an existing render_replica.py folder:

    <out>/semantic/frame_00000.png   16-bit PNG, Replica class id (0 = no hit or no label)
    <out>/semantic_classes.json      class id -> name for the classes that appear

Habitat's semantic sensor does not line up with the mesh under the replicaSDK stage, hence the ray-casting.

    python sim/render_semantic.py --data_root $REPLICA --scene room_0 --out data/room_0
"""
import argparse
import json
import os
import sys

import numpy as np
import open3d as o3d
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replica import load_tum  # noqa: E402


def read_instance_mesh(path):
    """Replica instance mesh (quad faces, one object id per face) -> vertices, triangles, object id per triangle."""
    with open(path, "rb") as f:
        n_v = n_f = None
        while True:
            ln = f.readline().decode().strip()
            if ln.startswith("element vertex"):
                n_v = int(ln.split()[-1])
            elif ln.startswith("element face"):
                n_f = int(ln.split()[-1])
            elif ln == "end_header":
                break
        vert = np.frombuffer(f.read(27 * n_v), dtype=np.dtype([("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)]))
        face = np.frombuffer(f.read(19 * n_f), dtype=np.dtype([("k", "u1"), ("v", "<u4", 4), ("o", "<u2")]))
    if not (face["k"] == 4).all():
        raise ValueError(f"{path}: expected quad faces only")
    q = face["v"].astype(np.int64)
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return vert["p"].astype(np.float32), tris, np.concatenate([face["o"], face["o"]])


def triangle_classes(sem_mesh):
    """Vertices, triangles and Replica class id per triangle of habitat/mesh_semantic.ply."""
    info = json.load(open(os.path.join(os.path.dirname(sem_mesh), "info_semantic.json")))
    lut = np.array(info["id_to_label"])
    V, F, obj = read_instance_mesh(sem_mesh)
    return V, F, np.where(lut > 0, lut, 0)[np.clip(obj, 0, len(lut) - 1)], info


def main():
    ap = argparse.ArgumentParser(description="Ray-cast Replica class labels along a scene folder's GT trajectory.")
    ap.add_argument("--data_root", required=True, help="replica_v1 folder")
    ap.add_argument("--scene", default="room_0")
    ap.add_argument("--out", required=True, help="render_replica.py output folder")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.out, "meta.json")))
    V, F, cls, info = triangle_classes(os.path.join(a.data_root, a.scene, "habitat", "mesh_semantic.ply"))
    tri_cls = np.append(cls, 0).astype(np.uint16)  # last entry for rays that miss
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V), o3d.core.Tensor(F.astype(np.uint32)))

    W, H, K = meta["width"], meta["height"], np.array(meta["K"])
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)

    _, c2ws = load_tum(os.path.join(a.out, "gt_pose.txt"))
    os.makedirs(os.path.join(a.out, "semantic"), exist_ok=True)
    seen = set()
    for i, T in enumerate(c2ws):
        d = d_cam @ T[:3, :3].T
        rays = np.concatenate([np.broadcast_to(T[:3, 3], d.shape), d], 1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["primitive_ids"].numpy().astype(np.int64)
        hit[hit >= len(F)] = -1
        labels = tri_cls[hit].reshape(H, W)
        seen.update(np.unique(labels).tolist())
        Image.fromarray(labels).save(os.path.join(a.out, "semantic", "frame_%05d.png" % i))

    names = {c["id"]: c["name"] for c in info["classes"]}
    with open(os.path.join(a.out, "semantic_classes.json"), "w") as f:
        json.dump({int(c): names.get(int(c), "none") for c in sorted(seen)}, f, indent=2)
    print(f"[semantic] {a.scene}: {len(c2ws)} frames, {len(seen)} classes -> {a.out}/semantic")


if __name__ == "__main__":
    main()
