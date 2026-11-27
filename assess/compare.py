#!/usr/bin/env python3
"""Compare SLAM maps before and after re-observation (baseline vs priority / coverage / random) against GT.

Each run needs assess.py and validate.py first. The first --runs entry is the baseline.

Alignment to the GT frame (--align): traj (default) fits SE(3) between estimated and GT positions
of the original-path keyframes, the same frames for every run; first uses only the first
keyframe's GT pose, as validate.py does. With first, a small rotation error at the start tilts
the whole map, and on room_0 that was enough to flip the conclusion, so comparisons use traj.

Reported per run:
  1. whole map      accuracy (map point to GT mesh), completeness and F-score (GT surface with a
                    map point within --cover_th), ATE on the original-path keyframes, number of
                    keyframes and of added ones (from added_views.frames in the scene meta.json),
                    and the position error of the added keyframes under the same alignment
  2. baseline targets  voxel centres the baseline flagged, in the GT frame; for each run the nearest
                    voxel within --match: true error, still flagged or not, C. Priority always flags
                    the top 15%, so this asks whether the same places got better. The same for
                    semantic targets with 1 - S, and the share of GT surface the baseline missed
                    that is now reconstructed.
  3. assessment     priority AUROC and the wrong-label share from validation.json

Outputs (--out): compare.json, compare.md, compare.png

    python assess/compare.py --mesh $REPLICA/room_0/mesh.ply --out results/compare_room_0 \
        --runs baseline:runs/room_0:results/assess_room_0 \
               priority:runs/room_0_plus_priority:results/assess_room_0_plus_priority \
               coverage:runs/room_0_plus_coverage:results/assess_room_0_plus_coverage \
               random:runs/room_0_plus_random:results/assess_room_0_plus_random
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
from frames import apply, keyframe_indices, slam_to_gt  # noqa: E402
from replica import tum_to_c2w  # noqa: E402
from validate import mesh_scene  # noqa: E402

COLORS = {"baseline": "#9AA5B1", "priority": "#D9822B", "coverage": "#2F6FB0", "random": "#7A7A7A"}


def align_se3(est, gt):
    """SE(3) (Umeyama, no scale) mapping est positions onto gt positions."""
    mu_e, mu_g = est.mean(0), gt.mean(0)
    U, _, Vt = np.linalg.svd((gt - mu_g).T @ (est - mu_e))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    T = np.eye(4)
    T[:3, :3] = U @ D @ Vt
    T[:3, 3] = mu_g - T[:3, :3] @ mu_e
    return T


def load_run(name, run, assess, scene, align):
    V = np.load(os.path.join(assess, "voxels.npz"))
    scene_dir = json.load(open(os.path.join(assess, "assessment.json")))["params"]["scene"]
    added = json.load(open(os.path.join(scene_dir, "meta.json"))).get("added_views", {}).get("frames", [])
    orig = ~np.isin(keyframe_indices(run), added)
    est = np.loadtxt(os.path.join(run, "camera_poses.txt")).reshape(-1, 4, 4)
    gt = tum_to_c2w(np.loadtxt(os.path.join(run, "gt_kf.txt"), ndmin=2))
    T_traj = align_se3(est[orig, :3, 3], gt[orig, :3, 3])
    T = T_traj if align == "traj" else slam_to_gt(run)
    cg = apply(T, V["centroid"].astype(float))
    err = scene.compute_distance(o3d.core.Tensor(cg.astype(np.float32))).numpy()
    vfile = os.path.join(assess, "validation.json")
    val = json.load(open(vfile)) if os.path.exists(vfile) else None
    return dict(name=name, run=run, V=V, T=T, T_traj=T_traj, err=err, cg=cg, val=val, orig=orig, est=est, gt=gt)


def map_metrics(r, scene, G_gt, base_missed, a):
    recon = apply(r["T"], np.asarray(o3d.io.read_point_cloud(os.path.join(r["run"], "combined_pcd.ply")).points))
    sub = np.random.default_rng(0).choice(len(recon), min(len(recon), a.n_acc), replace=False)  # mesh distance is slow
    acc = scene.compute_distance(o3d.core.Tensor(recon[sub].astype(np.float32))).numpy()
    covered = cKDTree(recon).query(G_gt, distance_upper_bound=a.cover_th, workers=-1)[0] < a.cover_th
    prec, comp = float((acc < a.cover_th).mean()), float(covered.mean())
    orig = r["orig"]
    res = np.linalg.norm(r["gt"][:, :3, 3] - apply(r["T_traj"], r["est"][:, :3, 3]), axis=1)  # ATE always uses traj
    return {
        "n_points": int(len(recon)),
        "accuracy_mean_m": round(float(acc.mean()), 4), "accuracy_median_m": round(float(np.median(acc)), 4),
        "completeness": round(comp, 3), "precision": round(prec, 3),
        "fscore": round(2 * prec * comp / max(prec + comp, 1e-9), 3),
        "newly_covered_of_base_missed": round(float(covered[base_missed].mean()), 3),
        "n_keyframes": int(len(orig)), "n_added_keyframes": int((~orig).sum()),
        "ate_rmse_orig_m": round(float(np.sqrt((res[orig] ** 2).mean())), 4),
        "added_kf_err_m": [round(float(e), 3) for e in res[~orig]],
    }


def target_metrics(r, targets, a):
    V, out = r["V"], {}
    tree = cKDTree(r["cg"])
    for kind, P in targets.items():
        d, j = tree.query(P, distance_upper_bound=a.match, workers=-1)
        hit = np.isfinite(d)
        j = j[hit]
        t = {"n_targets": int(len(P)), "matched": round(float(hit.mean()), 3)}
        if hit.any() and kind == "geometric":
            e = r["err"][j]
            t.update({"err_median_m": round(float(np.median(e)), 4),
                      "share_bad": round(float((e > a.err_th).mean()), 3),
                      "still_flagged": round(float((V["low_coverage"] | V["inconsistent"])[j].mean()), 3),
                      "C_median": round(float(np.median(V["C"][j])), 3)})
        elif hit.any() and "S" in V.files:
            t.update({"one_minus_S_mean": round(float(np.nanmean(1 - V["S"][j])), 3),
                      "still_flagged": round(float(V["semantic"][j].mean()), 3)})
        out[f"targets_{kind}"] = t
    return out


def main():
    ap = argparse.ArgumentParser(description="Compare SLAM maps before and after re-observation against the GT mesh.")
    ap.add_argument("--runs", nargs="+", required=True, help="name:slam_output:assess_output, baseline first")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--align", choices=["traj", "first"], default="traj")
    ap.add_argument("--err_th", type=float, default=0.02, help="true error above this is 'wrong' (m)")
    ap.add_argument("--cover_th", type=float, default=0.05, help="reconstructed / F-score threshold (m)")
    ap.add_argument("--match", type=float, default=0.075, help="baseline target and voxel this close are the same spot (m)")
    ap.add_argument("--n_gt", type=int, default=400000, help="GT surface samples")
    ap.add_argument("--n_acc", type=int, default=200000, help="map points sampled for accuracy")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import trimesh
    tm, scene = mesh_scene(a.mesh)
    G_gt, _ = trimesh.sample.sample_surface_even(tm, a.n_gt, seed=0)
    runs = [load_run(*s.split(":"), scene, a.align) for s in a.runs]
    base, BV = runs[0], runs[0]["V"]

    # baseline targets in the GT frame; after re-observation a surface moves a few cm at most, within --match
    targets = {"geometric": base["cg"][BV["low_coverage"] | BV["inconsistent"]]}
    if "semantic" in BV.files and BV["semantic"].any():
        targets["semantic"] = base["cg"][BV["semantic"]]
    base_recon = apply(base["T"], np.asarray(o3d.io.read_point_cloud(os.path.join(base["run"], "combined_pcd.ply")).points))
    base_missed = cKDTree(base_recon).query(G_gt, distance_upper_bound=a.cover_th, workers=-1)[0] >= a.cover_th

    res = {"params": vars(a), "runs": {}}
    for r in runs:
        out = {"map": map_metrics(r, scene, G_gt, base_missed, a), **target_metrics(r, targets, a)}
        if r["val"]:
            sv = r["val"]["surface_voxels"]
            out["assessment"] = {k: sv[k] for k in ("auroc_priority", "precision_flagged_bad", "recall_bad_flagged")}
            if "semantic" in r["val"]:
                out["assessment"]["share_label_wrong"] = r["val"]["semantic"]["all"]["share_label_wrong"]
        res["runs"][r["name"]] = out
    with open(os.path.join(a.out, "compare.json"), "w") as fp:
        json.dump(res, fp, indent=1)

    def added_err(o):
        e = o["map"]["added_kf_err_m"]
        return "%.3g / %.3g" % (np.median(e) * 100, max(e) * 100) if e else "-"
    rows = [("accuracy mean (cm)", lambda o: o["map"]["accuracy_mean_m"] * 100),
            ("completeness", lambda o: o["map"]["completeness"]),
            ("F-score @ %g cm" % (a.cover_th * 100), lambda o: o["map"]["fscore"]),
            ("baseline-missed GT now reconstructed", lambda o: o["map"]["newly_covered_of_base_missed"]),
            ("ATE, original path (cm)", lambda o: o["map"]["ate_rmse_orig_m"] * 100),
            ("keyframes (added)", lambda o: f'{o["map"]["n_keyframes"]} ({o["map"]["n_added_keyframes"]})'),
            ("added keyframe error, median / max (cm)", added_err),
            ("geometric targets: matched", lambda o: o["targets_geometric"]["matched"]),
            ("geometric targets: median error (cm)", lambda o: o["targets_geometric"]["err_median_m"] * 100),
            (f"geometric targets: error > {a.err_th * 100:g} cm", lambda o: o["targets_geometric"]["share_bad"]),
            ("geometric targets: still flagged", lambda o: o["targets_geometric"]["still_flagged"]),
            ("geometric targets: median C", lambda o: o["targets_geometric"]["C_median"]),
            ("semantic targets: mean 1 - S", lambda o: o["targets_semantic"]["one_minus_S_mean"]),
            ("semantic targets: still flagged", lambda o: o["targets_semantic"]["still_flagged"]),
            ("priority AUROC", lambda o: o["assessment"]["auroc_priority"]),
            ("wrong-label share", lambda o: o["assessment"]["share_label_wrong"])]

    def cell(f, o):
        try:
            v = f(o)
        except (KeyError, TypeError, ValueError):
            return "-"
        return f"{v:.3g}" if isinstance(v, float) else str(v)
    names = list(res["runs"])
    lines = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines += ["| " + label + " | " + " | ".join(cell(f, res["runs"][n]) for n in names) + " |" for label, f in rows]
    md = "\n".join(lines) + "\n"
    open(os.path.join(a.out, "compare.md"), "w").write(md)
    print(md)

    panels = [("completeness", rows[1][1]), ("accuracy mean (cm)", rows[0][1]),
              (f"baseline-flagged spots:\nshare error > {a.err_th * 100:g} cm", rows[9][1]),
              ("baseline-flagged spots:\nstill flagged", rows[10][1])]
    fig, ax = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.6))
    for A, (title, f) in zip(ax, panels):
        vals = []
        for n in names:
            try:
                vals.append(float(f(res["runs"][n])))
            except (KeyError, TypeError):
                vals.append(np.nan)
        A.bar(names, vals, color=[COLORS.get(n, "#4A5568") for n in names])
        for k, v in enumerate(vals):
            if np.isfinite(v):
                A.text(k, v, f"{v:.3g}", ha="center", va="bottom", fontsize=9)
        A.set_title(title, fontsize=10)
        A.tick_params(axis="x", labelsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "compare.png"), dpi=90)
    print("saved", os.path.join(a.out, "compare.png"))


if __name__ == "__main__":
    main()
