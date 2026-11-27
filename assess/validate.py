#!/usr/bin/env python3
"""Check an assessment against the simulation ground truth. This is the only place GT is used.

1. Reconstructed voxels: do the flagged voxels have larger true error? True error = distance from
   the voxel centre (moved to the GT frame) to the GT mesh. Reported as AUROC (0.5 = chance) and
   precision / recall of the flagged set. With --sem_mesh, the voxel's majority class is compared
   with the GT class at that spot, and 1 - S is scored on finding the wrong ones.
2. Missing surface: GT surface that was not reconstructed, is it labelled unknown (correct) or
   free (wrong, the assessment thinks it is empty)?

    python assess/validate.py --run runs/room_0 --assess results/assess_room_0 \
        --mesh $REPLICA/room_0/mesh.ply --sem_mesh $REPLICA/room_0/habitat/mesh_semantic.ply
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
import trimesh
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
from frames import apply, slam_to_gt  # noqa: E402
from render_semantic import triangle_classes  # noqa: E402

NAMES = {0: "unknown", 1: "free", 2: "surface"}
CLASS_TABLE = os.path.join(HERE, "..", "configs", "replica_to_ade20k.json")


def auroc(score, positive):
    """Mann-Whitney AUROC; NaN scores are dropped."""
    ok = np.isfinite(score)
    s, y = score[ok], positive[ok]
    if y.all() or not y.any():
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def mesh_scene(path):
    tm = trimesh.load(path, process=False)  # Replica faces are quads; trimesh splits them
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(tm.vertices, np.float32)), o3d.core.Tensor(np.asarray(tm.faces, np.uint32)))
    return tm, scene


def label_errors(V, cg, assess_dir, sem_mesh):
    """Which voxels have the wrong majority class, and which lie within 5 cm of a GT class boundary."""
    Vs, Fs, tri_cls, _ = triangle_classes(sem_mesh)
    ss = o3d.t.geometry.RaycastingScene()
    ss.add_triangles(o3d.core.Tensor(Vs), o3d.core.Tensor(Fs.astype(np.uint32)))
    gt_cls = tri_cls[ss.compute_closest_points(o3d.core.Tensor(cg.astype(np.float32)))["primitive_ids"].numpy()]
    params = json.load(open(os.path.join(assess_dir, "assessment.json")))["params"]
    src = params["sem"]
    scored = V["n_votes"] >= 2
    if src == "semantic":   # GT labels: same class ids
        wrong = V["sem_label"] != gt_cls
    else:                   # OneFormer: ADE20K names, matched through the class table
        rep = json.load(open(os.path.join(params["scene"], "semantic_classes.json")))
        ade = json.load(open(os.path.join(params["scene"], f"{src}_classes.json")))["id_to_name"]
        table = {k: v for k, v in json.load(open(CLASS_TABLE)).items() if not k.startswith("_")}
        gname = np.array([rep.get(str(c), "none") for c in gt_cls])
        pname = np.array([ade.get(str(c), "?") for c in V["sem_label"]])
        scored &= np.isin(gname, list(table))
        syn = {n: {w.strip() for w in n.split(",")} for n in set(pname)}   # ADE20K names are synonym lists
        wrong = np.array([not (syn[p] & set(table.get(g, []))) for g, p in zip(gname, pname)])
    # boundary: triangle centres and edge midpoints of two or more classes within 5 cm
    Pm = np.concatenate([Vs[Fs].mean(1)] + [(Vs[Fs[:, i]] + Vs[Fs[:, j]]) / 2 for i, j in ((0, 1), (1, 2), (0, 2))])
    Cm = np.tile(tri_cls, 4)
    near = np.array([len(set(Cm[i])) >= 2 for i in cKDTree(Pm).query_ball_point(cg, 0.05, workers=-1)])
    return src, scored, wrong & scored, near


def main():
    ap = argparse.ArgumentParser(description="Validate an assessment against the simulation GT mesh.")
    ap.add_argument("--run", required=True, help="SLAM output folder")
    ap.add_argument("--assess", required=True, help="assess.py output folder")
    ap.add_argument("--mesh", required=True, help="GT mesh.ply")
    ap.add_argument("--sem_mesh", default=None, help="Replica habitat/mesh_semantic.ply, for the S(v) check")
    ap.add_argument("--err_th", type=float, default=0.02, help="true error above this is 'wrong' (m)")
    ap.add_argument("--cover_th", type=float, default=0.05, help="GT point with a map point this close is reconstructed (m)")
    ap.add_argument("--n_gt", type=int, default=400000, help="GT surface samples")
    a = ap.parse_args()

    V = np.load(os.path.join(a.assess, "voxels.npz"))
    T = slam_to_gt(a.run)
    tm, scene = mesh_scene(a.mesh)

    # 1. reconstructed voxels
    cg = apply(T, V["centroid"].astype(float))
    err = scene.compute_distance(o3d.core.Tensor(cg.astype(np.float32))).numpy()
    bad = err > a.err_th
    G, C = V["G"], V["C"]
    flagged = V["low_coverage"] | V["inconsistent"]
    q1 = {
        "n_surface_voxels": int(len(err)), "err_median_m": round(float(np.median(err)), 4),
        "share_bad": round(float(bad.mean()), 3),
        "auroc_priority": round(auroc(V["priority"], bad), 3),
        "auroc_1_minus_C": round(auroc(1 - C, bad), 3),
        "auroc_G": round(auroc(G, bad), 3),
        "auroc_through_ratio": round(auroc(V["through_ratio"], bad), 3),
        "auroc_G_term": round(auroc(rankdata(np.nan_to_num(G, nan=np.nanmedian(G))) + rankdata(V["through_ratio"]), bad), 3),
        "spearman_G_err": round(float(spearmanr(G, err, nan_policy="omit")[0]), 3),
        "err_median_flagged_vs_not": [round(float(np.median(err[flagged])), 4), round(float(np.median(err[~flagged])), 4)],
        "precision_flagged_bad": round(float(bad[flagged].mean()), 3) if flagged.any() else None,
        "recall_bad_flagged": round(float(flagged[bad].mean()), 3) if bad.any() else None,
    }
    has_S = "S" in V.files
    if has_S:   # S is not in priority; this only shows whether it carries geometric signal
        q1["auroc_1_minus_S"] = round(auroc(1 - V["S"], bad), 3)

    q_sem, wrong = None, None
    if has_S and a.sem_mesh:
        src, scored, wrong, near = label_errors(V, cg, a.assess, a.sem_mesh)
        comps = [("1_minus_S", 1 - V["S"]), ("heat", V["sem_heat"]), ("1_minus_conf", 1 - V["sem_conf"])]

        def block(m):
            return {"n": int(m.sum()), "share_label_wrong": round(float(wrong[m].mean()), 3),
                    "auroc_label_wrong": {k: round(auroc(x[m], wrong[m]), 3) for k, x in comps}}
        q_sem = {"source": src, "all": block(scored), "interior": block(scored & ~near),
                 "boundary_5cm": block(scored & near),
                 "recall_wrong_flagged": round(float(V["semantic"][wrong].mean()), 3) if wrong.any() else None}

    # 2. GT surface that was not reconstructed: what label did the assessment give it?
    G_gt, _ = trimesh.sample.sample_surface_even(tm, a.n_gt, seed=0)
    recon = np.asarray(o3d.io.read_point_cloud(os.path.join(a.run, "combined_pcd.ply")).points)
    d, _ = cKDTree(apply(T, recon)).query(G_gt, workers=-1)
    covered = d < a.cover_th
    Ps = apply(np.linalg.inv(T), G_gt)
    ijk = np.floor((Ps - V["origin"]) / float(V["voxel"])).astype(int)
    inside = np.all((ijk >= 0) & (ijk < V["shape"]), axis=1)
    lab = np.full(len(Ps), -1)
    lab[inside] = V["labels"][tuple(ijk[inside].T)]

    def breakdown(m):
        out = {"n": int(m.sum()), "outside_grid": round(float((lab[m] == -1).mean()), 3)}
        out.update({NAMES[k]: round(float((lab[m] == k).mean()), 3) for k in NAMES})
        return out

    res = {"surface_voxels": q1,
           "missing_surface": {"completeness": round(float(covered.mean()), 3),
                               "missed_gt": breakdown(~covered), "covered_gt": breakdown(covered)}}
    if q_sem:
        res["semantic"] = q_sem
    with open(os.path.join(a.assess, "validation.json"), "w") as fp:
        json.dump(res, fp, indent=1)
    print(json.dumps(res, indent=1))
    plot(os.path.join(a.assess, "validation.png"), V, cg, err, flagged, G_gt, covered, lab, wrong)


def plot(path, V, cg, err, flagged, G_gt, covered, lab, wrong):
    """Top-down views in the GT frame: the scores, the decision, and the two checks."""
    has_S = "S" in V.files
    fig, ax = plt.subplots(2, 4 if has_S else 3, figsize=(32 if has_S else 24, 11))
    order = np.argsort(cg[:, 2])
    maps = [(V["C"], "C(v) coverage (low = weak)", "viridis", 1.0),
            (np.nan_to_num(V["G"], nan=0) * 100, "G(v) depth residual spread (cm)", "magma", 4.0)]
    if has_S:
        maps.append((1 - np.nan_to_num(V["S"], nan=1), "1 - S(v) semantic inconsistency", "magma", 0.3))
    maps.append((err * 100, "True error vs GT mesh (cm)", "magma", 4.0))
    for k, (val, title, cmap, vmax) in enumerate(maps):
        sc = ax[0, k].scatter(cg[order, 0], cg[order, 1], c=val[order], s=1.5, cmap=cmap, vmin=0, vmax=vmax)
        fig.colorbar(sc, ax=ax[0, k])
        ax[0, k].set_title(title)

    A = ax[1, 0]
    A.scatter(cg[~flagged, 0], cg[~flagged, 1], s=1.0, c="#C8C8C8", label="keep")
    A.scatter(cg[V["low_coverage"], 0], cg[V["low_coverage"], 1], s=2.5, c="#2F6FB0", label="low coverage")
    A.scatter(cg[V["inconsistent"], 0], cg[V["inconsistent"], 1], s=2.5, c="#D9822B", label="inconsistent")
    if has_S:
        A.scatter(cg[V["semantic"], 0], cg[V["semantic"], 1], s=2.5, c="#8E44AD", label="semantic")
    A.set_title(f"Flagged for re-observation (top {100 * flagged.mean():.0f}% priority)")
    A.legend(loc="upper right", markerscale=6, fontsize=9)

    A = ax[1, 1]
    A.hist([err[flagged] * 100, err[~flagged] * 100], bins=40, range=(0, 6), density=True,
           color=["#D9822B", "#9AA5B1"], label=["flagged", "not flagged"])
    A.set_xlabel("true error (cm)")
    A.set_title("True error, flagged vs not flagged")
    A.legend()

    A = ax[1, 2]
    A.scatter(G_gt[covered, 0], G_gt[covered, 1], s=0.2, c="#BBBBBB", label="reconstructed")
    m = ~covered
    for k, col, name in ((0, "#E08A00", "missed, labelled unknown"), (1, "#C0262D", "missed, labelled free (wrong)"),
                         (2, "#2F6FB0", "missed, labelled surface"), (-1, "#7A7A7A", "missed, outside grid")):
        s = m & (lab == k)
        A.scatter(G_gt[s, 0], G_gt[s, 1], s=0.3, c=col, label=f"{name} ({100 * s.sum() / max(m.sum(), 1):.0f}%)")
    A.set_title("GT surface not reconstructed")
    A.legend(loc="upper right", markerscale=12, fontsize=8)

    if has_S:
        A = ax[1, 3]
        if wrong is not None:
            A.scatter(cg[:, 0], cg[:, 1], s=1.0, c="#C8C8C8", label="label right")
            A.scatter(cg[wrong, 0], cg[wrong, 1], s=2.5, c="#C0262D", label="majority label wrong")
            A.scatter(cg[V["semantic"], 0], cg[V["semantic"], 1], s=4, facecolors="none", edgecolors="#8E44AD",
                      linewidths=0.4, label="flagged semantic")
            A.legend(loc="upper right", markerscale=4, fontsize=8)
        A.set_title("Majority label vs GT")
    for A in ax.ravel():
        if A is not ax[1, 1]:
            A.set_aspect("equal")
            A.set_xlabel("x (m)")
            A.set_ylabel("y (m)")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    print("saved", path)


if __name__ == "__main__":
    main()
