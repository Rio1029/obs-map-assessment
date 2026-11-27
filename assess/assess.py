#!/usr/bin/env python3
"""Observation-aware assessment of a SLAM map: which regions should be observed again, and why.

Inputs are the SLAM map (combined_pcd.ply), the estimated keyframe poses and the depth the SLAM
was given (frames.py). No ground truth. A voxel grid is built in SLAM world coordinates; each voxel
is surface (map points in it), free (a depth ray passed through) or unknown.

  H(v)  observation history: which keyframes hit each surface voxel, and from which direction
  C(v)  coverage, mean of three terms in [0, 1]: number of views (n / n0), angular spread of
        the viewing directions (span / span0), and the share of frames that should see the voxel
        and actually return depth there
  G(v)  geometric consistency: the voxel centre is projected into every frame that sees it and
        compared with that frame's depth. Two parts: the spread (std) of the residual, and the
        see-through ratio, the share of frames whose depth lies more than --thru behind the voxel
        (the frame saw through it, so the space is empty). Occluded samples and depth edges are skipped.
  S(v)  semantic consistency: the voxel is projected into every frame that sees it and the top-k
        class probabilities are added into 12 viewing-direction bins. S = 1 - normalised entropy of
        the pooled distribution (1 = every view agrees on one class). The direction-bin disagreement
        ("heat") is kept as an output for view selection; it is not part of S.

Decision: priority = mean of the percentile ranks of (1 - C) and the G term (mean rank of the
residual spread and the see-through ratio). The top --top share is flagged, labelled
low_coverage or inconsistent by the larger rank. S stays out of priority; the lowest --sem_top
share of S is flagged as semantic. Free voxels next to unknown space are frontier.

Outputs (--out):
  assessment.json  parameters, summary, regions to re-observe
  voxels.npz       grid and per-voxel H/C/G/S, used by validate.py and select_views.py

    python assess/assess.py --run runs/room_0 --scene data/room_0 --sem semantic_oneformer_L \
        --out results/assess_room_0
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frames import load_frames, load_map  # noqa: E402

LABEL_UNKNOWN, LABEL_FREE, LABEL_SURFACE = 0, 1, 2


def pixel_rays(K, H, W, stride):
    v, u = np.mgrid[stride // 2:H:stride, stride // 2:W:stride]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    return u.ravel(), v.ravel(), rays.reshape(-1, 3)


def project(P, c2w, K, H, W):
    """World points -> (u, v, z, inside the image and in front of the camera)."""
    w2c = np.linalg.inv(c2w)
    Q = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = Q[:, 2]
    zs = np.where(z > 1e-6, z, 1.0)
    u = np.rint(K[0, 0] * Q[:, 0] / zs + K[0, 2]).astype(int)
    v = np.rint(K[1, 1] * Q[:, 1] / zs + K[1, 2]).astype(int)
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, z, ok


class Grid:
    def __init__(self, lo, hi, voxel):
        self.voxel = voxel
        self.origin = np.asarray(lo, float)
        self.shape = tuple(int(n) for n in np.ceil((np.asarray(hi) - lo) / voxel) + 1)

    def index(self, P):
        ijk = np.floor((P - self.origin) / self.voxel).astype(int)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        return ijk, ok

    def linear(self, ijk):
        return np.ravel_multi_index(ijk.T, self.shape)

    def center(self, lin):
        return (np.stack(np.unravel_index(lin, self.shape), -1) + 0.5) * self.voxel + self.origin


def backproject(f, stride, dmax):
    H, W = f.depth.shape
    u, v, rays = pixel_rays(f.K, H, W, stride)
    d = f.depth[v, u]
    ok = (d > 0.1) & (d < dmax)
    Pc = rays[ok] * d[ok, None]
    return Pc @ f.c2w[:3, :3].T + f.c2w[:3, 3]


def build_grid(map_pts, frames, voxel, margin, dmax):
    # include space the depth reached but the map dropped, so it can be labelled unknown
    seen = [backproject(f, 16, dmax) for f in frames]
    P = np.concatenate([map_pts, *seen, np.stack([f.c2w[:3, 3] for f in frames])])
    lo, hi = np.percentile(P, 0.1, axis=0), np.percentile(P, 99.9, axis=0)  # ignore a few flying points
    return Grid(lo - margin, hi + margin, voxel)


def map_voxels(map_pts, grid):
    ijk, ok = grid.index(map_pts)
    lin = grid.linear(ijk[ok])
    vox, inv, cnt = np.unique(lin, return_inverse=True, return_counts=True)
    cent = np.stack([np.bincount(inv, map_pts[ok, k]) for k in range(3)], -1) / cnt[:, None]
    return vox, cent


def observation_history(frames, grid, vox, stride, dmax):
    """H(v): one record per (map voxel, frame) with the mean hit point and viewing direction."""
    keys, pts, dirs = [], [], []
    for fi, f in enumerate(frames):
        P = backproject(f, stride, dmax)
        ijk, ok = grid.index(P)
        P, lin = P[ok], grid.linear(ijk[ok])
        keep = np.isin(lin, vox)
        P, lin = P[keep], lin[keep]
        D = P - f.c2w[:3, 3]
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        u, inv, cnt = np.unique(lin, return_inverse=True, return_counts=True)
        keys.append(np.stack([u, np.full_like(u, fi)], -1))
        pts.append(np.stack([np.bincount(inv, P[:, k]) for k in range(3)], -1) / cnt[:, None])
        d = np.stack([np.bincount(inv, D[:, k]) for k in range(3)], -1)
        dirs.append(d / np.linalg.norm(d, axis=1, keepdims=True))
    keys, pts, dirs = np.concatenate(keys), np.concatenate(pts), np.concatenate(dirs)
    obs_vox = np.searchsorted(vox, keys[:, 0])
    return {"obs_vox": obs_vox, "obs_frame": keys[:, 1], "obs_pt": pts, "obs_dir": dirs}


def carve_free(frames, grid, surface_mask, stride, dmax):
    """Voxels on the ray from the camera to just before the depth hit are free."""
    free = np.zeros(grid.shape, bool)
    step = grid.voxel * 0.5
    for f in frames:
        H, W = f.depth.shape
        u, v, rays = pixel_rays(f.K, H, W, stride)
        d = f.depth[v, u]
        ok = (d > 0.1) & (d < dmax)
        rays, d = rays[ok], d[ok]
        norm = np.linalg.norm(rays, axis=1)
        t = np.arange(0.1, dmax, step)
        for s in range(0, len(t), 64):  # in chunks to bound memory
            ts = t[s:s + 64]
            keep = ts[None, :] * norm[:, None] < d[:, None] * norm[:, None] - 1.5 * grid.voxel
            if not keep.any():
                break
            r_i, t_i = np.nonzero(keep)
            P = (rays[r_i] * ts[t_i, None]) @ f.c2w[:3, :3].T + f.c2w[:3, 3]
            ijk, okg = grid.index(P)
            ijk = ijk[okg]
            free[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    return free & ~surface_mask


def coverage(H, n_vox, vis_count, n0, span0):
    """C(v) from view count, angular spread and the share of expected views that returned depth."""
    n_obs = np.bincount(H["obs_vox"], minlength=n_vox)
    m = np.stack([np.bincount(H["obs_vox"], H["obs_dir"][:, k], minlength=n_vox) for k in range(3)], -1)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    cosang = np.clip(np.einsum("ij,ij->i", H["obs_dir"], m[H["obs_vox"]]), -1, 1)
    half = np.zeros(n_vox)
    np.maximum.at(half, H["obs_vox"], np.degrees(np.arccos(cosang)))
    span = 2 * half
    valid_ratio = np.clip(n_obs / np.maximum(vis_count, 1), 0, 1)
    C = (np.minimum(1, n_obs / n0) + np.minimum(1, span / span0) + valid_ratio) / 3
    return {"n_obs": n_obs, "span_deg": span, "valid_ratio": valid_ratio, "mean_dir": m, "C": C}


def depth_and_edges(f, med_size, edge):
    """Median-filtered depth and a mask of smooth pixels (no depth edge in the window)."""
    D = ndimage.median_filter(f.depth, size=med_size)
    span = ndimage.maximum_filter(D, size=med_size) - ndimage.minimum_filter(D, size=med_size)
    return D, span < edge * np.maximum(D, 0.5)


def consistency(frames, centroids, band, med_size, edge, thru_th):
    """G(v): residual std, see-through ratio and number of frames that should see each voxel."""
    n = len(centroids)
    s1, s2, cnt, viol, vis = (np.zeros(n) for _ in range(5))
    for f in frames:
        H, W = f.depth.shape
        D, smooth = depth_and_edges(f, med_size, edge)
        u, v, z, ok = project(centroids, f.c2w, f.K, H, W)
        idx = np.nonzero(ok)[0]
        d = D[v[idx], u[idx]]
        good = (d > 0.1) & smooth[v[idx], u[idx]]
        idx, d = idx[good], d[good]
        r = d - z[idx]
        inb = np.abs(r) <= band   # same surface: residual is meaningful
        seen = r >= -band         # r < -band means occluded
        np.add.at(s1, idx[inb], r[inb])
        np.add.at(s2, idx[inb], r[inb] ** 2)
        np.add.at(cnt, idx[inb], 1)
        np.add.at(viol, idx[r > thru_th], 1)
        np.add.at(vis, idx[seen], 1)
    mean = s1 / np.maximum(cnt, 1)
    G = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - mean ** 2, 0))
    G[cnt < 2] = np.nan
    return {"G": G, "through_ratio": viol / np.maximum(vis, 1), "n_consistent": cnt, "vis_count": vis}


def direction_bins():
    """12 bins = icosahedron vertices; neighbouring bins = its 30 edges."""
    g = (1 + 5 ** 0.5) / 2
    V = np.array([[0, s1, s2 * g] for s1 in (-1, 1) for s2 in (-1, 1)]
                 + [[s1, s2 * g, 0] for s1 in (-1, 1) for s2 in (-1, 1)]
                 + [[s2 * g, 0, s1] for s1 in (-1, 1) for s2 in (-1, 1)], float)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    a, b = np.nonzero(np.triu(V @ V.T > 0.4, 1))  # neighbours have cos = 1/sqrt(5)
    return V, np.stack([a, b], -1)


def entropy2(P):
    return -(P * np.log2(np.where(P > 0, P, 1))).sum(-1)


def semantic_consistency(frames, centroids, band, med_size, min_bin_votes=2):
    """S(v) = 1 - normalised entropy of the class distribution pooled over all views.

    Each frame that sees the voxel (|depth residual| <= band) votes with the top-k class
    probabilities of the pixel it projects to, into the direction bin of the viewing ray.
    Also returned:
      conf      mean top-1 probability of the votes
      heat      share of neighbouring bin pairs (each with >= min_bin_votes frames) whose top class differs
      bin_heat  the same per bin, used to avoid the most confusing direction when re-observing
    """
    n = len(centroids)
    bins, edges = direction_bins()
    nb = len(bins)
    vox_ids, labels, probs, vbins, per_frame = [], [], [], [], []
    for f in frames:
        H, W = f.depth.shape
        D, _ = depth_and_edges(f, med_size, 1.0)
        u, v, z, ok = project(centroids, f.c2w, f.K, H, W)
        idx = np.nonzero(ok)[0]
        d = D[v[idx], u[idx]]
        keep = (d > 0.1) & (np.abs(d - z[idx]) <= band)   # occluded or seen-through frames do not vote
        idx, uu, vv = idx[keep], u[idx][keep], v[idx][keep]
        c, p = f.sem[vv, uu], f.sem_p[vv, uu]               # m x k
        k = c.shape[1]
        b = np.argmax((centroids[idx] - f.c2w[:3, 3]) @ bins.T, 1)
        vox_ids.append(np.repeat(idx, k))
        labels.append(c.ravel())
        probs.append(p.ravel())
        vbins.append(np.repeat(b, k))
        per_frame.append(np.stack([idx, b, p[:, 0]], 1))
    vox_ids, labels, probs, vbins = (np.concatenate(x) for x in (vox_ids, labels, probs, vbins))
    per_frame = np.concatenate(per_frame)
    fi, fb = per_frame[:, 0].astype(int), per_frame[:, 1].astype(int)
    classes, lab = np.unique(labels, return_inverse=True)
    n_cls = len(classes)
    cnt = np.zeros((n, nb, n_cls), np.float32)
    np.add.at(cnt, (vox_ids, vbins, lab), probs)

    votes = np.bincount(fi, minlength=n)
    conf = np.bincount(fi, per_frame[:, 2], minlength=n) / np.maximum(votes, 1)
    bin_votes = np.zeros((n, nb), int)
    np.add.at(bin_votes, (fi, fb), 1)
    tot = cnt.sum(1)                                      # n x classes, all directions
    top = cnt.argmax(-1)                                  # n x 12, top class per bin
    ok_e = (bin_votes[:, edges[:, 0]] >= min_bin_votes) & (bin_votes[:, edges[:, 1]] >= min_bin_votes)
    dis = ok_e & (top[:, edges[:, 0]] != top[:, edges[:, 1]])
    heat = dis.sum(1) / np.maximum(ok_e.sum(1), 1)
    bin_heat, bin_n = np.zeros((n, nb)), np.zeros((n, nb))
    for e, (i, j) in enumerate(edges):
        for kk in (i, j):
            bin_heat[:, kk] += dis[:, e]
            bin_n[:, kk] += ok_e[:, e]
    bin_heat /= np.maximum(bin_n, 1)
    P = tot / np.maximum(tot.sum(-1, keepdims=True), 1e-12)
    E = entropy2(P) / np.log2(max(n_cls, 2))
    S = 1 - E
    S[votes < 2] = np.nan
    return {"S": S, "sem_heat": heat, "sem_entropy": E, "sem_conf": conf,
            "sem_bin_heat": bin_heat.astype(np.float32), "sem_bins_seen": (bin_votes > 0).sum(1),
            "sem_label": classes[tot.argmax(1)], "n_votes": votes.astype(int), "dir_bins": bins}


def frontier_mask(labels):
    near_unknown = ndimage.binary_dilation(labels == LABEL_UNKNOWN, structure=ndimage.generate_binary_structure(3, 1))
    return (labels == LABEL_FREE) & near_unknown


def regions(mask, grid, min_vox, kind, extra=None):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    if n == 0:
        return []
    sizes = np.bincount(lab.ravel())
    out = []
    for rid in np.nonzero(sizes >= min_vox)[0]:
        if rid == 0:
            continue
        lin = np.flatnonzero(lab == rid)
        P = grid.center(lin)
        r = {"type": kind, "n_voxels": int(len(lin)), "centroid": P.mean(0).round(3).tolist(),
             "bbox_min": P.min(0).round(3).tolist(), "bbox_max": P.max(0).round(3).tolist()}
        if extra is not None:
            r.update(extra(lin))
        out.append(r)
    return sorted(out, key=lambda r: -r["n_voxels"])


def nan_mean(x):
    return round(float(np.nanmean(x)), 4) if np.isfinite(x).any() else None


def main():
    ap = argparse.ArgumentParser(description="Observation-aware assessment of a SLAM map.")
    ap.add_argument("--run", required=True, help="SLAM output folder (camera_poses.txt, gt_kf.txt, combined_pcd.ply)")
    ap.add_argument("--scene", required=True, help="SLAM input folder (depth/, intrinsic.txt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sem", default="semantic_oneformer_L", help="label folder inside --scene; '' to skip S(v)")
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--margin", type=float, default=2.0, help="grid padding beyond everything seen (m)")
    ap.add_argument("--dmax", type=float, default=6.0, help="max depth used (m)")
    ap.add_argument("--stride", type=int, default=4, help="pixel stride for H(v)")
    ap.add_argument("--carve_stride", type=int, default=8, help="pixel stride for free-space carving")
    ap.add_argument("--n0", type=float, default=8, help="C(v): views that count as enough")
    ap.add_argument("--span0", type=float, default=45, help="C(v): angular spread that counts as enough (deg)")
    ap.add_argument("--band", type=float, default=0.10, help="G/S: residual within which a frame sees the voxel (m)")
    ap.add_argument("--med", type=int, default=5, help="G/S: median filter size on depth (px)")
    ap.add_argument("--thru", type=float, default=0.03, help="G: depth this far behind the voxel counts as see-through (m)")
    ap.add_argument("--edge", type=float, default=0.03, help="G: local depth range above depth x this is an edge")
    ap.add_argument("--sem_min_bin", type=int, default=2, help="S: frames a direction bin needs to count for heat")
    ap.add_argument("--top", type=float, default=0.15, help="share of voxels flagged by priority")
    ap.add_argument("--sem_top", type=float, default=0.05, help="share of voxels flagged as semantic (S = 1 never)")
    ap.add_argument("--min_vox", type=int, default=20, help="smallest region reported (voxels)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    frames = load_frames(a.run, a.scene, sem=a.sem)
    map_pts = load_map(a.run)
    grid = build_grid(map_pts, frames, a.voxel, a.margin, a.dmax)
    vox, cent = map_voxels(map_pts, grid)
    n_vox = len(vox)
    print(f"[assess] {len(frames)} keyframes, {len(map_pts)} map points -> {n_vox} voxels, grid {grid.shape}")

    H = observation_history(frames, grid, vox, a.stride, a.dmax)
    G = consistency(frames, cent, a.band, a.med, a.edge, a.thru)
    C = coverage(H, n_vox, G["vis_count"], a.n0, a.span0)
    S = semantic_consistency(frames, cent, a.band, a.med, a.sem_min_bin) if frames[0].sem is not None else None

    labels = np.full(grid.shape, LABEL_UNKNOWN, np.uint8)
    surf = np.zeros(grid.shape, bool)
    surf.flat[vox] = True
    labels[carve_free(frames, grid, surf, a.carve_stride, a.dmax)] = LABEL_FREE
    labels[surf] = LABEL_SURFACE
    front = frontier_mask(labels)

    r_c = rankdata(1 - C["C"]) / n_vox
    g = G["G"].copy()
    g[np.isnan(g)] = np.nanmedian(g)   # fewer than two views: no spread, use the median
    r_g = rankdata((rankdata(g) + rankdata(G["through_ratio"])) / 2) / n_vox
    ranks = [r_c, r_g]
    priority = np.mean(ranks, 0)
    flag = priority >= np.quantile(priority, 1 - a.top)
    why = np.argmax(ranks, 0)          # ties go to coverage
    low_c, incons = flag & (why == 0), flag & (why == 1)
    sem_bad = np.zeros(n_vox, bool)
    if S is not None:
        s_ = np.nan_to_num(S["S"], nan=1.0)
        sem_bad = (s_ < 1) & (s_ <= np.quantile(s_, a.sem_top))

    pos = {v: i for i, v in enumerate(vox)}

    def stats(lin):
        i = np.array([pos[x] for x in lin])
        md = C["mean_dir"][i].mean(0)
        r = {"mean_C": round(float(C["C"][i].mean()), 3), "mean_G": nan_mean(G["G"][i]),
             "mean_view_dir": (md / np.linalg.norm(md)).round(3).tolist()}
        if S is not None:
            r["mean_S"] = nan_mean(S["S"][i])
            bh = S["sem_bin_heat"][i].sum(0)
            if bh.max() > 0:   # direction with the most class disagreement
                r["hot_view_dir"] = S["dir_bins"][int(bh.argmax())].round(3).tolist()
        return r

    def mask(sel):
        m = np.zeros(grid.shape, bool)
        m.flat[vox[sel]] = True
        return m

    regs = (regions(mask(low_c), grid, a.min_vox, "low_coverage", stats)
            + regions(mask(incons), grid, a.min_vox, "inconsistent", stats)
            + regions(mask(sem_bad), grid, a.min_vox, "semantic", stats)
            + regions(front, grid, a.min_vox * 5, "frontier"))
    for i, r in enumerate(regs):
        r["id"] = i

    summary = {
        "frames": len(frames), "grid_shape": list(grid.shape), "voxel": a.voxel, "origin": grid.origin.round(4).tolist(),
        "frame": "SLAM world (first keyframe camera)",
        "voxels": {"surface": n_vox, "free": int((labels == LABEL_FREE).sum()),
                   "unknown": int((labels == LABEL_UNKNOWN).sum()), "frontier": int(front.sum())},
        "C": {"median": round(float(np.median(C["C"])), 3), "p10": round(float(np.percentile(C["C"], 10)), 3)},
        "G_m": {"median": round(float(np.nanmedian(G["G"])), 4), "p90": round(float(np.nanpercentile(G["G"], 90)), 4)},
        "through_ratio": {"share_gt0": round(float((G["through_ratio"] > 0).mean()), 3),
                          "p90": round(float(np.percentile(G["through_ratio"], 90)), 3)},
        "flagged": {"low_coverage": int(low_c.sum()), "inconsistent": int(incons.sum()), "semantic": int(sem_bad.sum())},
        "n_obs": {"median": float(np.median(C["n_obs"])), "single_view_share": round(float((C["n_obs"] == 1).mean()), 3)},
    }
    if S is not None:
        summary["S"] = {"median": round(float(np.nanmedian(S["S"])), 3), "p10": round(float(np.nanpercentile(S["S"], 10)), 3),
                        "share_heat_gt0": round(float((S["sem_heat"] > 0).mean()), 3),
                        "mean_conf": round(float(np.mean(S["sem_conf"][S["n_votes"] > 0])), 3), "source": a.sem}
    with open(os.path.join(a.out, "assessment.json"), "w") as fp:
        json.dump({"params": vars(a), "summary": summary, "regions": regs}, fp, indent=1)
    sem_keys = ("S", "sem_heat", "sem_entropy", "sem_conf", "sem_bin_heat", "sem_bins_seen", "sem_label", "n_votes", "dir_bins")
    np.savez_compressed(os.path.join(a.out, "voxels.npz"), origin=grid.origin, voxel=a.voxel, shape=grid.shape,
                        labels=labels, frontier=front, vox=vox, centroid=cent.astype(np.float32),
                        n_obs=C["n_obs"], span_deg=C["span_deg"], valid_ratio=C["valid_ratio"], C=C["C"],
                        G=G["G"], through_ratio=G["through_ratio"], priority=priority,
                        low_coverage=low_c, inconsistent=incons, semantic=sem_bad,
                        obs_vox=H["obs_vox"], obs_frame=H["obs_frame"], obs_dir=H["obs_dir"].astype(np.float32),
                        frame_ids=np.array([f.idx for f in frames]), **({k: S[k] for k in sem_keys} if S else {}))
    print(json.dumps(summary, indent=1))
    print(f"[assess] {len(regs)} regions -> {a.out}/assessment.json")


if __name__ == "__main__":
    main()
