#!/usr/bin/env python3
"""Insert rendered re-observation views into the original frame sequence, so SLAM can be re-run on it.

--order interleave (default) puts each new view right after the keyframe of the baseline run that
shares the most depth points with it. The SLAM processes one submap at a time, and a view only
registers well when it sits in the same submap as frames that saw the same area. With --order append
all views go after the last frame; on room_0 that put 4 of 16 views 0.5-4.9 m off.

The overlap uses only what the SLAM knows: each view's depth, placed with its SLAM-frame pose
(views_<strategy>_slam.txt from select_views.py), is projected into every baseline keyframe
(estimated pose + that frame's depth); the keyframe with the most points within --tol wins.

Frames are renumbered from 0 and gt_pose.txt timestamps are frame / fps, so gt_kf.txt and the
assessment still line up. meta.json gets added_views.frames (new frame numbers of the views) and
added_views.source_frame (original number of every frame, "view_j" for the new ones). Semantic
folders of the original frames are copied with the new numbering; segment the new views afterwards.

    python sim/merge_views.py --base data/room_0 --views data/views_room0/render_priority \
        --views_slam data/views_room0/views_priority_slam.txt --run runs/room_0 --out data/room_0_plus_priority
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replica import load_tum  # noqa: E402


def frame_ids(d):
    return sorted(int(f[6:11]) for f in os.listdir(d) if f.startswith("frame_"))


def read_tum_rows(path):
    return [ln.split() for ln in open(path) if ln.strip() and not ln.startswith("#")]


def load_depth(d, i):
    return np.asarray(Image.open(os.path.join(d, "depth", f"frame_{i:05d}.png")), np.float32) / 1000.0


def overlap(depth_v, T_v, depth_k, T_k, K, stride, tol):
    """Number of view depth points that land inside keyframe k and agree with its depth within tol."""
    H, W = depth_v.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    z = depth_v[v, u]
    ok = z > 0
    P = np.stack([(u[ok] - K[0, 2]) * z[ok] / K[0, 0], (v[ok] - K[1, 2]) * z[ok] / K[1, 1], z[ok]], -1)
    Pw = P @ T_v[:3, :3].T + T_v[:3, 3]
    w2k = np.linalg.inv(T_k)
    Pk = Pw @ w2k[:3, :3].T + w2k[:3, 3]
    Pk = Pk[Pk[:, 2] > 0.1]
    uk = np.round(K[0, 0] * Pk[:, 0] / Pk[:, 2] + K[0, 2]).astype(int)
    vk = np.round(K[1, 1] * Pk[:, 1] / Pk[:, 2] + K[1, 2]).astype(int)
    inside = (uk >= 0) & (uk < W) & (vk >= 0) & (vk < H)
    dk = depth_k[vk[inside], uk[inside]]
    return int(((dk > 0) & (np.abs(dk - Pk[inside, 2]) < tol)).sum())


def main():
    ap = argparse.ArgumentParser(description="Merge rendered re-observation views into a scene folder.")
    ap.add_argument("--base", required=True, help="original scene folder (rgb/, depth/, intrinsic.txt, gt_pose.txt)")
    ap.add_argument("--views", required=True, help="views rendered with render_replica.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", choices=["interleave", "append"], default="interleave")
    ap.add_argument("--views_slam", help="interleave: views_<strategy>_slam.txt from select_views.py")
    ap.add_argument("--run", help="interleave: baseline SLAM output (camera_poses.txt, gt_kf.txt)")
    ap.add_argument("--tol", type=float, default=0.05, help="interleave: depth agreement (m)")
    ap.add_argument("--stride", type=int, default=8, help="interleave: pixel stride on the view depth")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.order == "interleave" and not (a.views_slam and a.run):
        sys.exit("--order interleave needs --views_slam and --run")

    if os.path.exists(a.out):
        if not a.overwrite:
            sys.exit(f"{a.out} exists; pass --overwrite")
        shutil.rmtree(a.out)
    base_meta = json.load(open(os.path.join(a.base, "meta.json")))
    view_meta = json.load(open(os.path.join(a.views, "meta.json")))
    for key in ("width", "height", "hfov", "depth_noise", "noise_k"):
        if base_meta.get(key) != view_meta.get(key):
            sys.exit(f"{key} differs: base {base_meta.get(key)} vs views {view_meta.get(key)}; render with the same settings")

    n = len(frame_ids(os.path.join(a.base, "rgb")))
    k = len(frame_ids(os.path.join(a.views, "rgb")))

    # original frame each view goes after
    after = [n - 1] * k
    if a.order == "interleave":
        K = np.loadtxt(os.path.join(a.base, "intrinsic.txt"))[:3, :3]
        c2w = np.loadtxt(os.path.join(a.run, "camera_poses.txt")).reshape(-1, 4, 4)
        kf = np.rint(np.loadtxt(os.path.join(a.run, "gt_kf.txt"), usecols=0, ndmin=1) * a.fps).astype(int)
        if len(kf) != len(c2w) or kf.max() >= n:
            sys.exit(f"keyframes of {a.run} do not match {a.base}")
        kf_depth = [load_depth(a.base, i) for i in kf]
        _, Tv = load_tum(a.views_slam)
        if len(Tv) != k:
            sys.exit(f"{a.views_slam} has {len(Tv)} poses, {a.views} has {k} frames")
        for j in range(k):
            dv = load_depth(a.views, j)
            score = [overlap(dv, Tv[j], dk, Tk, K, a.stride, a.tol) for dk, Tk in zip(kf_depth, c2w)]
            after[j] = int(kf[int(np.argmax(score))])
            print(f"[merge] view {j}: after frame {after[j]} ({max(score)} shared points)")

    order = []  # (source, frame)
    for i in range(n):
        order.append(("base", i))
        order += [("views", j) for j in range(k) if after[j] == i]
    src_dir = {"base": a.base, "views": a.views}
    for sub in ("rgb", "depth"):
        os.makedirs(os.path.join(a.out, sub))
        for new, (s, i) in enumerate(order):
            shutil.copyfile(os.path.join(src_dir[s], sub, f"frame_{i:05d}.png"),
                            os.path.join(a.out, sub, f"frame_{new:05d}.png"))
    shutil.copyfile(os.path.join(a.base, "intrinsic.txt"), os.path.join(a.out, "intrinsic.txt"))

    rows = {s: [r[1:] for r in read_tum_rows(os.path.join(d, "gt_pose.txt"))] for s, d in src_dir.items()}
    with open(os.path.join(a.out, "gt_pose.txt"), "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw  (c2w, OpenCV camera, mesh.ply world frame)\n")
        for new, (s, i) in enumerate(order):
            f.write("%.6f %s\n" % (new / a.fps, " ".join(rows[s][i])))

    new_of_base = {i: new for new, (s, i) in enumerate(order) if s == "base"}
    for name in os.listdir(a.base):  # semantic folders and class lists of the original frames
        src = os.path.join(a.base, name)
        if name.startswith("semantic") and os.path.isdir(src):
            os.makedirs(os.path.join(a.out, name))
            for fn in os.listdir(src):
                i = int(fn[6:11])
                shutil.copyfile(os.path.join(src, fn), os.path.join(a.out, name, f"frame_{new_of_base[i]:05d}{fn[11:]}"))
        elif name.startswith("semantic") and name.endswith(".json"):
            shutil.copyfile(src, os.path.join(a.out, name))

    added = [new for new, (s, _) in enumerate(order) if s == "views"]
    meta = dict(base_meta, n_frames=n + k, added_views=dict(
        source=os.path.abspath(a.views), base=os.path.abspath(a.base), order=a.order, n=k, frames=added,
        source_frame=[i if s == "base" else f"view_{i}" for s, i in order]))
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[merge] {n} frames + {k} views -> {a.out} (new frames {added})")


if __name__ == "__main__":
    main()
