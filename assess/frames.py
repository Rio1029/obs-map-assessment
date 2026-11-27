"""Load a SLAM run as assessment input: estimated pose, K, depth and 2D labels per keyframe.

Only what the SLAM itself knows is used: camera_poses.txt (estimated c2w, SLAM world = first
camera), and the depth and K it was given. Ground truth stays out; validate.py is the only
script that reads it.

Labels for S(v) come from the <scene>/<sem> folder: semantic/ holds GT class ids from
render_semantic.py (png, one class with probability 1), semantic_oneformer*/ holds the top-k
classes and probabilities from segment.py (npz).

Keyframe numbers come from the timestamps in gt_kf.txt (timestamp x fps = frame number).
"""
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class Frame:
    idx: int                         # frame number in the scene folder
    c2w: np.ndarray                  # 4x4, SLAM estimate
    K: np.ndarray                    # 3x3
    depth: np.ndarray                # HxW in metres, 0 = invalid
    sem: np.ndarray | None = None    # HxWxk class ids (top k)
    sem_p: np.ndarray | None = None  # HxWxk probabilities


def load_K(path):
    return np.loadtxt(path)[:3, :3]


def keyframe_indices(run_dir, fps=30.0):
    t = np.loadtxt(os.path.join(run_dir, "gt_kf.txt"), usecols=0, ndmin=1)
    return np.rint(t * fps).astype(int)


def load_map(run_dir):
    """The point cloud being assessed, in SLAM world coordinates."""
    import open3d as o3d
    return np.asarray(o3d.io.read_point_cloud(os.path.join(run_dir, "combined_pcd.ply")).points)


def load_sem(sem_dir, i):
    png = os.path.join(sem_dir, f"frame_{i:05d}.png")
    if os.path.exists(png):
        c = np.asarray(Image.open(png), np.int64)[..., None]
        return c, np.ones(c.shape, np.float32)
    z = np.load(os.path.join(sem_dir, f"frame_{i:05d}.npz"))
    return z["cls"].astype(np.int64), z["prob"].astype(np.float32)


def load_frames(run_dir, scene_dir, depth_scale=1000.0, fps=30.0, sem="semantic"):
    c2w = np.loadtxt(os.path.join(run_dir, "camera_poses.txt")).reshape(-1, 4, 4)
    kf = keyframe_indices(run_dir, fps)
    if len(kf) != len(c2w):
        raise ValueError(f"{len(c2w)} poses but {len(kf)} keyframes in gt_kf.txt")
    K = load_K(os.path.join(scene_dir, "intrinsic.txt"))
    sem_dir = os.path.join(scene_dir, sem) if sem else ""
    frames = []
    for i, T in zip(kf, c2w):
        d = np.asarray(Image.open(os.path.join(scene_dir, "depth", f"frame_{i:05d}.png")), np.float32)
        c = p = None
        if sem_dir and os.path.isdir(sem_dir):
            c, p = load_sem(sem_dir, i)
        frames.append(Frame(int(i), T, K, d / depth_scale, c, p))
    return frames


def slam_to_gt(run_dir):
    """SLAM world -> GT frame from the first keyframe's GT pose only."""
    from scipy.spatial.transform import Rotation
    est = np.loadtxt(os.path.join(run_dir, "camera_poses.txt")).reshape(-1, 4, 4)
    g = np.loadtxt(os.path.join(run_dir, "gt_kf.txt"), ndmin=2)
    gt0 = np.eye(4)
    gt0[:3, :3] = Rotation.from_quat(g[0, 4:8]).as_matrix()
    gt0[:3, 3] = g[0, 1:4]
    return gt0 @ np.linalg.inv(est[0])


def apply(T, P):
    return P @ T[:3, :3].T + T[:3, 3]
