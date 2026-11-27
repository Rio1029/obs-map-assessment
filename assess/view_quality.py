#!/usr/bin/env python3
"""3D quality figure: every SLAM map point coloured by the score of its voxel (red = re-observe).

The view is oblique from above with the walls cut at --zcut so the floor and furniture show.
GT surface that was not reconstructed is drawn in light grey for reference (the assessment itself
does not know it exists); --no_gt_context turns it off. A coloured point cloud in the GT frame is
saved next to the image.

--score: priority (default), C, G (the same rank-combined term priority uses), S, or err (true
error vs the GT mesh, for validation only, capped at --emax).

    quality_3d[_<score>].png, quality_pcd[_<score>].ply   in the --assess folder

    python assess/view_quality.py --run runs/room_0 --assess results/assess_room_0 \
        --mesh $REPLICA/room_0/mesh.ply --score C
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image
from scipy.spatial import cKDTree
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from frames import apply, slam_to_gt  # noqa: E402

TITLES = {"priority": "Re-observation\npriority", "C": "C(v) observation\ncoverage",
          "G": "G(v) geometric\nconsistency", "S": "S(v) semantic\nconsistency", "err": "True error\nvs GT mesh"}
LABELS = {"priority": ("Low quality\n(re-observe)", "High quality\n(well observed)"),
          "C": ("C = 0", "C = 1"),
          "G": ("Least consistent\n(rank in this map)", "Most consistent"),
          "S": ("S <= 0.85", "S = 1")}


def load_mesh(path):
    tm = trimesh.load(path, process=False)  # open3d cannot read Replica's quad faces
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(tm.vertices), o3d.utility.Vector3iVector(tm.faces))
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(tm.visual.vertex_colors)[:, :3] / 255.0)
    return mesh


def shot(geoms, path, lookat, point_size, size=(1600, 1000), crop=(150, 80, 1550, 1000)):
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=size[0], height=size[1], visible=False)
    for g in geoms:
        vis.add_geometry(g)
    opt = vis.get_render_option()
    opt.background_color = np.ones(3)
    opt.point_size = point_size
    opt.mesh_show_back_face = True
    vc = vis.get_view_control()
    vc.set_lookat(lookat)
    vc.set_front([-0.35, -0.75, 0.85])
    vc.set_up([0.0, 0.0, 1.0])
    vc.set_zoom(0.55)
    vis.poll_events()
    vis.update_renderer()
    img = np.asarray(vis.capture_screen_float_buffer(do_render=True))
    vis.destroy_window()
    Image.fromarray((img * 255).astype(np.uint8)).crop(crop).save(path)


def voxel_quality(V, score, err, emax):
    """Quality per map voxel, 0 = bad, 1 = good."""
    if score == "priority":
        return 1 - V["priority"]
    if score == "C":
        return V["C"]
    if score == "G":
        g = np.nan_to_num(V["G"], nan=np.nanmedian(V["G"]))
        return 1 - rankdata(rankdata(g) + rankdata(V["through_ratio"])) / len(g)
    if score == "S":   # most voxels are at 1 and the rest sit around 0.87-0.97, so stretch that range
        return np.clip((np.nan_to_num(V["S"], nan=1.0) - 0.85) / 0.15, 0, 1)
    return 1 - np.clip(err / emax, 0, 1)


def point_quality(points, V, q):
    """Quality of the voxel each SLAM-frame point falls in; NaN outside map voxels."""
    ijk = np.floor((points - V["origin"]) / float(V["voxel"])).astype(int)
    ok = np.all((ijk >= 0) & (ijk < V["shape"]), axis=1)
    lin = np.full(len(points), -1)
    lin[ok] = np.ravel_multi_index(ijk[ok].T, tuple(V["shape"]))
    pos = np.clip(np.searchsorted(V["vox"], lin), 0, len(V["vox"]) - 1)
    hit = ok & (V["vox"][pos] == lin)
    out = np.full(len(points), np.nan)
    out[hit] = q[pos[hit]]
    return out


def add_legend(img_path, out_path, title, cmap, gray, labels):
    img = Image.open(img_path)
    w, h = img.size
    fig = plt.figure(figsize=(w / 100 + 3.2, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, w / (w + 320), 1])
    ax.imshow(img)
    ax.axis("off")
    x0 = w / (w + 320)
    cax = fig.add_axes([x0 + 0.02, 0.2, 0.025, 0.6])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), cax=cax, ticks=[0, 1])
    cb.ax.set_yticklabels(labels, fontsize=15)
    cb.ax.tick_params(length=0)
    fig.text(x0 + 0.005, 0.83, title, fontsize=16, weight="bold")
    if gray:
        fig.text(x0 + 0.005, 0.1, "■", color="#D6D6D6", fontsize=22)
        fig.text(x0 + 0.03, 0.1, "not reconstructed\n(GT, reference only)", fontsize=13, va="bottom")
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Render the SLAM map coloured by assessment quality.")
    ap.add_argument("--run", required=True, help="SLAM output folder")
    ap.add_argument("--assess", required=True, help="assess.py output folder; images are saved here")
    ap.add_argument("--mesh", required=True, help="GT mesh.ply")
    ap.add_argument("--score", choices=list(TITLES), default="priority")
    ap.add_argument("--emax", type=float, default=0.04, help="err colour cap (m)")
    ap.add_argument("--zcut", type=float, default=0.0, help="drop everything above this z (m)")
    ap.add_argument("--no_gt_context", action="store_true", help="do not draw unreconstructed GT surface")
    a = ap.parse_args()

    V = np.load(os.path.join(a.assess, "voxels.npz"))
    P = np.asarray(o3d.io.read_point_cloud(os.path.join(a.run, "combined_pcd.ply")).points)
    T = slam_to_gt(a.run)
    mesh = load_mesh(a.mesh)
    err = None
    if a.score == "err":
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        err = scene.compute_distance(o3d.core.Tensor(apply(T, V["centroid"].astype(float)).astype(np.float32))).numpy()
    q = point_quality(P, V, voxel_quality(V, a.score, err, a.emax))
    keep = np.isfinite(q)
    cmap = plt.get_cmap("jet_r")   # red = bad
    Pg = apply(T, P[keep])

    bb = mesh.get_axis_aligned_bounding_box()
    below = Pg[:, 2] <= a.zcut
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pg[below]))
    pcd.colors = o3d.utility.Vector3dVector(cmap(q[keep][below])[:, :3])
    sfx = "" if a.score == "priority" else f"_{a.score}"
    o3d.io.write_point_cloud(os.path.join(a.assess, f"quality_pcd{sfx}.ply"), pcd)

    box = o3d.geometry.AxisAlignedBoundingBox(bb.min_bound, [*bb.max_bound[:2], a.zcut])
    outline = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(box)
    outline.paint_uniform_color([0.6, 0.6, 0.6])
    lookat = bb.get_center()
    lookat[2] = -0.6
    geoms = [pcd, outline]
    if not a.no_gt_context:
        d, _ = cKDTree(Pg[below]).query(np.asarray(mesh.vertices), distance_upper_bound=0.05, workers=-1)
        miss = d > 0.05
        ctx = o3d.geometry.TriangleMesh(mesh)
        ctx.remove_triangles_by_mask(~miss[np.asarray(ctx.triangles)].all(1))  # keep faces with no vertex reconstructed
        ctx.remove_unreferenced_vertices()
        ctx = ctx.crop(box)
        ctx.paint_uniform_color([0.86, 0.86, 0.86])
        ctx.compute_vertex_normals()
        geoms.append(ctx)
    raw = os.path.join(a.assess, "_quality_raw.png")
    shot(geoms, raw, lookat, 3.0)
    labels = LABELS.get(a.score, (f">= {a.emax * 100:.0f} cm", "0 cm"))
    name = f"quality_3d{sfx}.png"
    add_legend(raw, os.path.join(a.assess, name), TITLES[a.score], cmap, not a.no_gt_context, labels)
    os.remove(raw)
    print(f"[quality] {keep.sum()}/{len(P)} points coloured by {a.score} -> {a.assess}/{name}")


if __name__ == "__main__":
    main()
