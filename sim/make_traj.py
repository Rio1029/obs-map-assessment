#!/usr/bin/env python3
"""Camera trajectory that sees only part of a Replica room (TUM, c2w, mesh.ply frame).

The camera follows the shortest navmesh path between two points, faces the walking direction
and sweeps its head left and right. Areas off the path stay unseen or are seen from one side
only, which gives the assessment something to find.

    python sim/make_traj.py --data_root $REPLICA --scene room_0 --out data/room_0_traj.txt
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replica import look_c2w, make_sim, nav_to_world, save_tum, world_to_nav  # noqa: E402


def pick_path(pf, start, end, min_len, max_len, tries=500):
    import habitat_sim

    def snap(xy):
        return pf.snap_point(world_to_nav([xy[0], xy[1], pf.get_bounds()[0][1]]))

    for _ in range(tries):
        a = snap(start) if start else pf.get_random_navigable_point()
        b = snap(end) if end else pf.get_random_navigable_point()
        sp = habitat_sim.ShortestPath()
        sp.requested_start, sp.requested_end = a, b
        if pf.find_path(sp) and (start and end or min_len <= sp.geodesic_distance <= max_len):
            return np.array([nav_to_world(p) for p in sp.points]), sp.geodesic_distance
        if start and end:
            break
    raise RuntimeError("no path found; change --min_len/--max_len or --start/--end")


def resample(pts, step):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(0.0, s[-1] + 1e-9, step)
    return np.stack([np.interp(t, s, pts[:, k]) for k in range(3)], 1)


def main():
    ap = argparse.ArgumentParser(description="Generate a limited-view camera trajectory in a Replica scene.")
    ap.add_argument("--data_root", required=True, help="replica_v1 folder")
    ap.add_argument("--scene", default="room_0")
    ap.add_argument("--out", required=True, help="output TUM file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=float, nargs=2, help="start x y in world frame (random if omitted)")
    ap.add_argument("--end", type=float, nargs=2, help="end x y in world frame (random if omitted)")
    ap.add_argument("--min_len", type=float, default=3.0, help="min length of a random path (m)")
    ap.add_argument("--max_len", type=float, default=5.0, help="max length of a random path (m)")
    ap.add_argument("--step", type=float, default=0.02, help="distance per frame (m)")
    ap.add_argument("--cam_height", type=float, default=1.0, help="camera height above the navmesh (m)")
    ap.add_argument("--pitch", type=float, default=-10.0, help="pitch in degrees, negative = down")
    ap.add_argument("--sweep_amp", type=float, default=25.0, help="head sweep amplitude (deg)")
    ap.add_argument("--sweep_period", type=float, default=1.5, help="distance per sweep period (m)")
    ap.add_argument("--fps", type=float, default=30.0, help="for timestamps")
    a = ap.parse_args()

    sim, _ = make_sim(a.data_root, a.scene, width=64, height=48, sensors=("depth",))
    pf = sim.pathfinder
    pf.seed(a.seed)
    path, length = pick_path(pf, a.start, a.end, a.min_len, a.max_len)
    sim.close()

    pos = resample(path, a.step)
    pos[:, 2] += a.cam_height
    d = np.gradient(pos[:, :2], axis=0)
    heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    k = max(1, int(0.3 / a.step))  # smooth over 0.3 m so corners do not snap the head around
    heading = np.convolve(np.pad(heading, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
    s = np.arange(len(pos)) * a.step
    yaw = heading + np.deg2rad(a.sweep_amp) * np.sin(2 * np.pi * s / a.sweep_period)

    c2ws = [look_c2w(p, y, np.deg2rad(a.pitch)) for p, y in zip(pos, yaw)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_tum(a.out, np.arange(len(c2ws)) / a.fps, c2ws)
    print(f"[make_traj] {a.scene}: path {length:.2f} m, {len(c2ws)} frames, "
          f"start {path[0][:2].round(2)} end {path[-1][:2].round(2)} -> {a.out}")


if __name__ == "__main__":
    main()
