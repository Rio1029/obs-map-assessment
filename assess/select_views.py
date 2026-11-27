#!/usr/bin/env python3
"""Pick re-observation viewpoints from an assessment.

No path planning: the output is a set of independent camera poses that are rendered and fed to
the SLAM to update the map. Everything is computed in SLAM world coordinates from voxels.npz and
the estimated poses; no GT.

1. Targets: low_coverage, inconsistent and semantic voxels and the frontier, each split into
   connected components and then into --chunk metre pieces.
2. Candidates per target, camera looking at the target centre:
     low_coverage / inconsistent  at least --new_angle from the old mean viewing direction (a new
                                  direction is what changes C and G), not too oblique, 1-2 m away
     semantic                     away from the bin with the most class disagreement, 1.5-2.5 m away
                                  (the segmenter needs context)
     frontier                     from known free space, looking out into unknown space
   Plus global candidates on a --grid_step grid in free space x 8 yaws (also the pool for the
   random baseline). Cameras must sit in free voxels, --clearance from anything else, within
   --height_band of the original path height, and pitch at most --max_pitch.
3. Each candidate is ray-cast through the voxel grid (rays stop at surface voxels):
     geometric  flagged voxels hit x priority, full weight only from a direction bin the voxel
                has not been seen from, --old_dir otherwise
     semantic   semantic voxels hit x (1 - S), zero from the hottest bin
     unknown    unknown voxels crossed (up to --unk_depth past the first one) x --w_unk
   Candidates whose rays hit reconstructed surface less than --min_overlap of the time are dropped:
   the SLAM needs that overlap to register the new image.
4. Greedy choice of --k views by marginal gain (a voxel already covered does not count twice).

--strategy: priority (above), coverage (1 - C on all surface voxels), random (random global
candidates with enough overlap).

Outputs (--out):
  views_<strategy>.json      poses, source target and gains
  views_<strategy>_slam.txt  TUM poses, SLAM world frame
  views_<strategy>_gt.txt    TUM poses, GT frame, for render_replica.py. Converted with the first
                             keyframe's GT pose only (the robot knows where it started).
  views_<strategy>.png       top-down plot

    python assess/select_views.py --assess results/assess_room_0 --run runs/room_0 \
        --scene data/room_0 --out results/views_room_0
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assess import LABEL_FREE, LABEL_SURFACE, LABEL_UNKNOWN, direction_bins, pixel_rays  # noqa: E402
from frames import load_K, slam_to_gt  # noqa: E402


class VoxGrid:
    def __init__(self, V):
        self.origin = V["origin"].astype(float)
        self.voxel = float(V["voxel"])
        self.shape = tuple(int(s) for s in V["shape"])
        self.labels = V["labels"]

    def ijk(self, P):
        ijk = np.floor((P - self.origin) / self.voxel).astype(int)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=-1)
        return ijk, ok

    def lin(self, ijk):
        return np.ravel_multi_index(np.moveaxis(ijk, -1, 0), self.shape)

    def center(self, lin):
        return (np.stack(np.unravel_index(lin, self.shape), -1) + 0.5) * self.voxel + self.origin


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def look_at(p, target, up):
    """OpenCV c2w (x right, y down, z forward) at p looking at target."""
    f = target - p
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:  # looking straight up or down
        r = np.cross(f, [1.0, 0, 0]) if abs(f[0]) < 0.9 else np.cross(f, [0, 1.0, 0])
    r /= np.linalg.norm(r)
    T = np.eye(4)
    T[:3, :3] = np.stack([r, np.cross(f, r), f], 1)
    T[:3, 3] = p
    return T


def horizontal_axes(up):
    e1 = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(up, e1)


def angle_ok(d, ref, min_deg=None, max_deg=None):
    c = d @ ref
    ok = np.ones(len(d), bool)
    if min_deg is not None:
        ok &= c <= np.cos(np.deg2rad(min_deg))
    if max_deg is not None:
        ok &= c >= np.cos(np.deg2rad(max_deg))
    return ok


def chunks(lin, grid, size, min_n):
    P = grid.center(lin)
    key = np.floor((P - P.min(0)) / size).astype(int)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    return [lin[inv == g] for g in range(inv.max() + 1) if (inv == g).sum() >= min_n]


def components(mask, min_n):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(lab.ravel())
    return [np.flatnonzero(lab == r) for r in range(1, n + 1) if sizes[r] >= min_n]


def make_targets(V, grid, seen_dir, bins, a):
    """Targets with kind, centre, normal (outward direction for frontier), old mean viewing direction, hot bin."""
    vox = V["vox"]
    pos = np.full(int(np.prod(grid.shape)), -1)
    pos[vox] = np.arange(len(vox))
    targets = []
    for kind in ("low_coverage", "inconsistent", "semantic"):
        m = np.zeros(grid.shape, bool)
        m.flat[vox[V[kind]]] = True
        for comp in components(m, a.min_target):
            for lin in chunks(comp, grid, a.chunk, a.min_target // 2):
                idx = pos[lin]
                P = V["centroid"][idx].astype(float)
                c = P.mean(0)
                md = seen_dir[idx].sum(0)
                md = md / max(np.linalg.norm(md), 1e-9)      # camera -> voxel
                n = np.linalg.eigh(np.cov((P - c).T))[1][:, 0] if len(P) >= 3 else -md
                if n @ -md < 0:
                    n = -n                                     # normal points to the observed side
                hot = None
                if kind == "semantic":
                    h = V["sem_bin_heat"][idx].sum(0)
                    if h.max() > 0:
                        hot = bins[int(h.argmax())]
                targets.append(dict(kind=kind, center=c, normal=n, mean_dir=md, hot=hot, n=len(lin)))
    unk = grid.labels == LABEL_UNKNOWN
    for comp in components(V["frontier"], a.min_target * 5):
        for lin in chunks(comp, grid, a.chunk, a.min_target):
            ijk = np.stack(np.unravel_index(lin, grid.shape), -1)
            out = np.zeros(3)
            for ax in range(3):
                for s in (-1, 1):
                    q = ijk.copy()
                    q[:, ax] = np.clip(q[:, ax] + s, 0, grid.shape[ax] - 1)
                    out[ax] += s * unk[tuple(q.T)].sum()
            if np.linalg.norm(out) < 1e-9:
                continue
            targets.append(dict(kind="frontier", center=grid.center(lin).mean(0), normal=out / np.linalg.norm(out),
                                mean_dir=None, hot=None, n=len(lin)))
    return targets


def candidates_for(t, dirs, a, up):
    """(camera position, look-at point) pairs for target t; dirs are camera -> target."""
    if t["kind"] == "frontier":
        ok = angle_ok(dirs, t["normal"], max_deg=45)
        dists = (0.5, 1.0, 1.5)
    else:
        ok = angle_ok(-dirs, t["normal"], max_deg=70)
        if t["kind"] == "semantic":
            dists = (1.5, 2.0, 2.5)
            if t["hot"] is not None:
                ok &= angle_ok(dirs, t["hot"], min_deg=45)
        else:
            dists = (1.0, 1.5, 2.0)
            ok &= angle_ok(dirs, t["mean_dir"], min_deg=a.new_angle)
    ok &= np.abs(dirs @ up) <= np.sin(np.deg2rad(a.max_pitch))
    return [(t["center"] - d * r, t["center"]) for d in dirs[ok] for r in dists]


def valid_position(P, grid, clear_dist, up, h_lo, h_hi):
    ijk, inb = grid.ijk(P)
    ok = inb.copy()
    ok[inb] &= grid.labels[tuple(ijk[inb].T)] == LABEL_FREE
    ok[inb] &= clear_dist[tuple(ijk[inb].T)] >= 0
    h = P @ up
    return ok & (h >= h_lo) & (h <= h_hi)


def raycast(T, rays_cam, grid, ts, unk_steps):
    """Surface voxels hit, directions of the hitting rays, unknown voxels crossed, share of rays that hit."""
    d = rays_cam @ T[:3, :3].T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    P = T[:3, 3] + d[:, None, :] * ts[None, :, None]         # rays x samples x 3
    ijk, inb = grid.ijk(P)
    lab = np.full(inb.shape, -1, np.int8)
    lab[inb] = grid.labels[tuple(ijk[inb].T)]
    stop = (lab == LABEL_SURFACE) | (lab == -1)
    first = np.where(stop.any(1), stop.argmax(1), len(ts))
    hit = (first < len(ts)) & (lab[np.arange(len(d)), np.minimum(first, len(ts) - 1)] == LABEL_SURFACE)
    hit_lin = grid.lin(ijk[np.nonzero(hit)[0], first[hit]])
    k = np.arange(len(ts))[None, :]
    un = (lab == LABEL_UNKNOWN) & (k < first[:, None])
    fu = np.where(un.any(1), un.argmax(1), len(ts))
    un &= k < (fu + unk_steps)[:, None]                      # only a short stretch into unknown space
    unk_lin = np.unique(grid.lin(ijk[un])) if un.any() else np.zeros(0, int)
    return hit_lin, d[hit], unk_lin, hit.mean()


def main():
    ap = argparse.ArgumentParser(description="Select re-observation viewpoints from an assessment.")
    ap.add_argument("--assess", required=True, help="assess.py output folder")
    ap.add_argument("--run", required=True, help="SLAM output folder")
    ap.add_argument("--scene", required=True, help="scene folder (intrinsic.txt, meta.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--strategy", choices=["priority", "coverage", "random"], default="priority")
    ap.add_argument("--k", type=int, default=8, help="number of views")
    ap.add_argument("--chunk", type=float, default=1.0, help="target piece size (m)")
    ap.add_argument("--min_target", type=int, default=20, help="smallest target in voxels (frontier x 5)")
    ap.add_argument("--n_dirs", type=int, default=96, help="directions tried per target")
    ap.add_argument("--max_per_target", type=int, default=24)
    ap.add_argument("--new_angle", type=float, default=30.0, help="geometric targets: min angle to the old view direction")
    ap.add_argument("--max_pitch", type=float, default=40.0, help="max camera pitch (deg)")
    ap.add_argument("--grid_step", type=float, default=0.5, help="spacing of global candidates (m)")
    ap.add_argument("--max_global", type=int, default=400)
    ap.add_argument("--clearance", type=float, default=0.25, help="min distance from non-free voxels (m)")
    ap.add_argument("--height_band", type=float, default=0.8, help="camera height within the path height +- this (m)")
    ap.add_argument("--ray_stride", type=int, default=16, help="pixel stride for ray-casting")
    ap.add_argument("--dmax", type=float, default=5.0)
    ap.add_argument("--unk_depth", type=float, default=1.0, help="unknown space counted past the first unknown voxel (m)")
    ap.add_argument("--old_dir", type=float, default=0.25, help="geometric gain factor from an already-seen direction")
    ap.add_argument("--w_sem", type=float, default=1.0)
    ap.add_argument("--w_unk", type=float, default=0.005,
                    help="gain per unknown voxel; a flagged voxel is ~1 and a view often crosses 10k unknown voxels")
    ap.add_argument("--min_overlap", type=float, default=0.3, help="min share of rays that hit reconstructed surface")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    V = dict(np.load(os.path.join(a.assess, "voxels.npz")))
    grid = VoxGrid(V)
    bins, _ = direction_bins()
    n_vox = len(V["vox"])
    seen = np.zeros((n_vox, len(bins)), bool)                 # direction bins each voxel was seen from
    seen[V["obs_vox"], np.argmax(V["obs_dir"] @ bins.T, 1)] = True
    seen_dir = np.zeros((n_vox, 3))
    np.add.at(seen_dir, V["obs_vox"], V["obs_dir"])
    hot_bin = np.full(n_vox, -1)
    if "sem_bin_heat" in V:
        hb = V["sem_bin_heat"]
        hot_bin = np.where(hb.max(1) > 0, hb.argmax(1), -1)

    # gravity and height band from the estimated poses (camera y points down)
    est = np.loadtxt(os.path.join(a.run, "camera_poses.txt")).reshape(-1, 4, 4)
    up = -est[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    hp = est[:, :3, 3] @ up
    h_lo, h_hi = hp.min() - a.height_band, hp.max() + a.height_band
    clear_dist = ndimage.distance_transform_edt(grid.labels == LABEL_FREE) * grid.voxel - a.clearance

    targets = make_targets(V, grid, seen_dir, bins, a)
    dirs = fib_sphere(a.n_dirs)
    cands = []  # (c2w, source)
    for ti, t in enumerate(targets):
        pts = candidates_for(t, dirs, a, up)
        if not pts:
            continue
        P = np.array([p for p, _ in pts])
        keep = np.nonzero(valid_position(P, grid, clear_dist, up, h_lo, h_hi))[0]
        if len(keep) > a.max_per_target:
            keep = rng.choice(keep, a.max_per_target, replace=False)
        cands += [(look_at(P[i], pts[i][1], up), f"{t['kind']}#{ti}") for i in keep]
    n_targeted = len(cands)
    step = max(1, int(round(a.grid_step / grid.voxel)))
    gi = np.argwhere(grid.labels[::step, ::step, ::step] == LABEL_FREE) * step
    Pg = (gi + 0.5) * grid.voxel + grid.origin
    Pg = Pg[valid_position(Pg, grid, clear_dist, up, h_lo, h_hi)]
    if len(Pg) > a.max_global // 8:
        Pg = Pg[rng.choice(len(Pg), a.max_global // 8, replace=False)]
    e1, e2 = horizontal_axes(up)
    for p in Pg:
        for yaw in np.arange(8) * np.pi / 4:   # 8 headings, 10 degrees down
            f = np.cos(yaw) * e1 + np.sin(yaw) * e2 - np.tan(np.deg2rad(10)) * up
            cands.append((look_at(p, p + f, up), "global"))
    kinds = ", ".join(f"{k} {sum(t['kind'] == k for t in targets)}" for k in ("low_coverage", "inconsistent", "semantic", "frontier"))
    print(f"[views] {len(targets)} targets ({kinds}), {n_targeted} targeted + {len(cands) - n_targeted} global candidates")

    K = load_K(os.path.join(a.scene, "intrinsic.txt"))
    meta = json.load(open(os.path.join(a.scene, "meta.json")))
    _, _, rays = pixel_rays(K, meta["height"], meta["width"], a.ray_stride)
    ts = np.arange(grid.voxel, a.dmax, grid.voxel * 0.8)
    unk_steps = int(a.unk_depth / (grid.voxel * 0.8))
    pos = np.full(int(np.prod(grid.shape)), -1)
    pos[V["vox"]] = np.arange(n_vox)
    geo_flag = V["low_coverage"] | V["inconsistent"]
    one_minus_S = 1 - np.nan_to_num(V["S"], nan=1.0) if "S" in V else np.zeros(n_vox)
    gains = []
    for T, src in cands:
        hit_lin, hdir, unk_lin, overlap = raycast(T, rays, grid, ts, unk_steps)
        idx = pos[hit_lin]
        okv = idx >= 0
        idx, hdir = idx[okv], hdir[okv]
        b = np.argmax(hdir @ bins.T, 1)
        new = ~seen[idx, b]
        if a.strategy == "coverage":
            w_geo = (1 - V["C"][idx]) * np.where(new, 1.0, a.old_dir)
            sem_w = np.zeros(len(idx))
        else:
            w_geo = geo_flag[idx] * V["priority"][idx] * np.where(new, 1.0, a.old_dir)
            sem_w = V["semantic"][idx] * one_minus_S[idx] * (b != hot_bin[idx])
        u, first = np.unique(idx, return_index=True)          # one count per voxel
        gains.append(dict(vox=u, geo=w_geo[first], sem=sem_w[first], unk=unk_lin, overlap=float(overlap), src=src, T=T))
    usable = [i for i, g in enumerate(gains) if g["overlap"] >= a.min_overlap]
    print(f"[views] {len(usable)}/{len(gains)} candidates see >= {a.min_overlap:.0%} reconstructed surface")

    chosen = []
    best_geo, best_sem = np.zeros(n_vox), np.zeros(n_vox)
    seen_unk = np.zeros(int(np.prod(grid.shape)), bool)
    w_unk = 0.0 if a.strategy == "coverage" else a.w_unk
    if a.strategy == "random":   # global candidates only; targeted ones already lean toward flagged areas
        order = rng.permutation([i for i in usable if gains[i]["src"] == "global"])[:a.k]
    for step_i in range(a.k):
        if a.strategy == "random":
            if step_i >= len(order):
                break
            i = int(order[step_i])
        else:
            best, i = -1.0, None
            taken = {c["i"] for c in chosen}
            for j in usable:
                if j in taken:
                    continue
                g = gains[j]
                m = (np.maximum(g["geo"] - best_geo[g["vox"]], 0).sum()
                     + a.w_sem * np.maximum(g["sem"] - best_sem[g["vox"]], 0).sum()
                     + w_unk * (~seen_unk[g["unk"]]).sum())
                if m > best:
                    best, i = m, j
            if i is None or best <= 0:
                break
        g = gains[i]
        mg = np.maximum(g["geo"] - best_geo[g["vox"]], 0).sum()
        ms = np.maximum(g["sem"] - best_sem[g["vox"]], 0).sum()
        mu = int((~seen_unk[g["unk"]]).sum())
        best_geo[g["vox"]] = np.maximum(best_geo[g["vox"]], g["geo"])
        best_sem[g["vox"]] = np.maximum(best_sem[g["vox"]], g["sem"])
        seen_unk[g["unk"]] = True
        chosen.append(dict(i=i, src=g["src"], overlap=round(g["overlap"], 3), gain_geo=round(float(mg), 2),
                           gain_sem=round(float(ms), 2), new_unknown=mu, c2w=g["T"].round(5).tolist()))
        print(f"[views] {len(chosen)}: {g['src']:18s} geo {mg:7.1f}  sem {ms:6.1f}  unknown {mu:5d}  overlap {g['overlap']:.2f}")

    tag = f"views_{a.strategy}"
    for frame, M, label in (("slam", np.eye(4), "SLAM world"), ("gt", slam_to_gt(a.run), "mesh.ply world")):
        with open(os.path.join(a.out, f"{tag}_{frame}.txt"), "w") as fp:
            fp.write(f"# timestamp tx ty tz qx qy qz qw  (c2w, OpenCV camera, {label} frame)\n")
            for t, c in enumerate(chosen):
                T = M @ np.array(c["c2w"])
                q = Rotation.from_matrix(T[:3, :3]).as_quat()
                fp.write("%.6f %s %s\n" % (t, " ".join("%.6f" % v for v in T[:3, 3]), " ".join("%.9f" % v for v in q)))
    summary = {"params": vars(a), "n_targets": len(targets), "n_candidates": len(cands), "n_usable": len(usable),
               "total": {"geo": round(float(best_geo.sum()), 1), "sem": round(float(best_sem.sum()), 1),
                         "unknown": int(seen_unk.sum())},
               "views": chosen}
    with open(os.path.join(a.out, f"{tag}.json"), "w") as fp:
        json.dump(summary, fp, indent=1)
    plot(os.path.join(a.out, f"{tag}.png"), V, grid, up, est, chosen, a.strategy)
    print(f"[views] {len(chosen)} views -> {a.out}/{tag}_gt.txt; covered geo {best_geo.sum():.0f}, "
          f"sem {best_sem.sum():.0f}, unknown {seen_unk.sum()}")


def plot(path, V, grid, up, est, chosen, strategy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e1, e2 = horizontal_axes(up)

    def xy(P):
        return np.stack([P @ e1, P @ e2], -1)
    C = xy(V["centroid"].astype(float))
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(C[:, 0], C[:, 1], s=1, c="#C9CED6", label="map")
    for kind, col in (("low_coverage", "#D9822B"), ("inconsistent", "#C0392B"), ("semantic", "#8E44AD")):
        ax.scatter(C[V[kind], 0], C[V[kind], 1], s=2, c=col, label=kind)
    F = xy(grid.center(np.flatnonzero(V["frontier"])))
    ax.scatter(F[::5, 0], F[::5, 1], s=0.3, c="#4A90D9", alpha=0.3, label="frontier")
    path_xy = xy(est[:, :3, 3])
    ax.plot(path_xy[:, 0], path_xy[:, 1], "-", c="#2C3E50", lw=1.5, label="SLAM path")
    for n, c in enumerate(chosen):
        T = np.array(c["c2w"])
        p, f = xy(T[:3, 3]), xy(T[:3, 2])
        f = f / max(np.linalg.norm(f), 1e-9) * 0.5
        ax.arrow(p[0], p[1], f[0], f[1], width=0.03, color="#16A085", length_includes_head=True)
        ax.text(p[0], p[1], str(n + 1), fontsize=11, weight="bold", color="#0B5345")
    ax.set_aspect("equal")
    ax.set_title(f"Selected views ({strategy}), SLAM frame, top-down")
    ax.legend(loc="upper right", fontsize=8, markerscale=4)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
