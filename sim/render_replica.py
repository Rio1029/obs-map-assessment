#!/usr/bin/env python3
"""Render RGB-D along a TUM trajectory in a Replica scene, in ScanNet-style folder layout.

    <out>/rgb/frame_00000.png      RGB, colour-corrected with --color_gain
    <out>/depth/frame_00000.png    16-bit PNG, mm
    <out>/intrinsic.txt            4x4 K
    <out>/gt_pose.txt              GT c2w (TUM), for evaluation only
    <out>/meta.json                scene, GT mesh path, render settings
    <out>/preview.jpg              a few RGB and depth frames

    python sim/render_replica.py --data_root $REPLICA --scene room_0 \
        --traj data/room_0_traj.txt --out data/room_0 --depth_noise d435
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replica import intrinsics, load_tum, make_sim, set_camera  # noqa: E402


def add_d435_noise(depth, rng, k):
    """Simplified D435 noise, sigma(z) = k z^2 (k = 0.0025 gives about 1 cm at 2 m)."""
    noisy = depth + rng.normal(size=depth.shape).astype(np.float32) * k * depth ** 2
    return np.where(depth > 0, np.maximum(noisy, 0.0), 0.0)


def color_fix(rgb, gain):
    """Per-channel gain. Habitat renders Replica darker and warmer than the mesh vertex colours,
    and the relation is close to linear per channel. The default gain was fitted on room_0 by
    back-projecting rendered pixels onto the nearest GT vertex (colour error 0.35-0.47 -> 0.04-0.06)."""
    return np.clip(np.round(rgb.astype(np.float32) * np.asarray(gain, np.float32)), 0, 255).astype(np.uint8)


def preview(rgbs, depths, path, depth_vis_max=5.0):
    top = np.concatenate(rgbs, 1)
    bot = np.concatenate([(np.clip(d / depth_vis_max, 0, 1) * 255).astype(np.uint8) for d in depths], 1)
    grid = np.concatenate([top, np.repeat(bot[..., None], 3, 2)], 0)
    Image.fromarray(grid).resize((grid.shape[1] // 2, grid.shape[0] // 2)).save(path, quality=90)


def main():
    ap = argparse.ArgumentParser(description="Render RGB-D along a trajectory in a Replica scene.")
    ap.add_argument("--data_root", required=True, help="replica_v1 folder")
    ap.add_argument("--scene", default="room_0")
    ap.add_argument("--traj", required=True, help="TUM trajectory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--hfov", type=float, default=69.0, help="horizontal FOV in degrees (69 ~ D435 RGB)")
    ap.add_argument("--depth_noise", choices=["none", "d435"], default="none")
    ap.add_argument("--noise_k", type=float, default=0.0025, help="d435 noise, sigma = k z^2")
    ap.add_argument("--depth_max", type=float, default=0.0, help="zero depth beyond this range (m), 0 = off")
    ap.add_argument("--color_gain", type=float, nargs=3, default=[1.82, 2.08, 2.73], help="1 1 1 = no correction")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    if os.path.exists(a.out):
        if not a.overwrite:
            sys.exit(f"{a.out} exists; pass --overwrite")
        shutil.rmtree(a.out)
    for sub in ("rgb", "depth"):
        os.makedirs(os.path.join(a.out, sub))

    _, c2ws = load_tum(a.traj)
    sim, agent = make_sim(a.data_root, a.scene, a.width, a.height, a.hfov)
    rng = np.random.default_rng(a.seed)
    K = intrinsics(a.width, a.height, a.hfov)
    pick = set(np.linspace(0, len(c2ws) - 1, 5).astype(int).tolist())
    prev_rgb, prev_depth, valid = [], [], []

    for i, T in enumerate(c2ws):
        set_camera(agent, T)
        obs = sim.get_sensor_observations()
        rgb, depth = color_fix(obs["rgb"][..., :3], a.color_gain), obs["depth"].astype(np.float32)
        if a.depth_noise == "d435":
            depth = add_d435_noise(depth, rng, a.noise_k)
        if a.depth_max > 0:
            depth[depth > a.depth_max] = 0.0
        name = "frame_%05d.png" % i
        Image.fromarray(rgb).save(os.path.join(a.out, "rgb", name))
        Image.fromarray(np.round(depth * 1000).clip(0, 65535).astype(np.uint16)).save(os.path.join(a.out, "depth", name))
        valid.append((depth > 0).mean())
        if i in pick:
            prev_rgb.append(rgb)
            prev_depth.append(depth)
    sim.close()

    K4 = np.eye(4)
    K4[:3, :3] = K
    np.savetxt(os.path.join(a.out, "intrinsic.txt"), K4, fmt="%.6f")
    shutil.copyfile(a.traj, os.path.join(a.out, "gt_pose.txt"))
    preview(prev_rgb, prev_depth, os.path.join(a.out, "preview.jpg"))
    meta = dict(scene=a.scene, gt_mesh=os.path.abspath(os.path.join(a.data_root, a.scene, "mesh.ply")),
                world_frame="mesh.ply (z-up)", pose_convention="c2w, OpenCV camera, TUM order",
                n_frames=len(c2ws), width=a.width, height=a.height, hfov=a.hfov, K=K.tolist(),
                color_gain=a.color_gain, depth_unit="mm", depth_noise=a.depth_noise, noise_k=a.noise_k,
                depth_max=a.depth_max, seed=a.seed, traj=os.path.abspath(a.traj))
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[render] {a.scene}: {len(c2ws)} frames -> {a.out} (valid depth {100 * np.mean(valid):.1f}%)")


if __name__ == "__main__":
    main()
