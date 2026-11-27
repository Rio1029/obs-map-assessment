# Observation-aware map assessment

Find the parts of a SLAM map that should be observed again, say why (too few views, views that disagree on the geometry, or views that disagree on the class), and pick camera poses to observe them from.

The assessment runs after mapping, per 5 cm voxel, and uses only what the SLAM has: the map, the estimated keyframe poses, the depth it was given and 2D labels. Ground truth is used only by the validation and comparison scripts. Everything is tested in simulation (Replica + Habitat-Sim), where the true error of every voxel is known.

![pipeline](docs/pipeline.png)

Related work in the same group: [Lphuong06/Explore-map](https://github.com/Lphuong06/Explore-map) makes a per-frame, online re-observation decision with direction-aware semantic evidence on the same SLAM backbone. This repository is the offline, per-voxel side with GT validation and view selection.

## Method

**Voxel grid.** Map points mark surface voxels. Depth rays carve free space. Everything else is unknown, and free voxels next to unknown ones are frontier.

**Scores per surface voxel.**

- `H(v)`, observation history: every (voxel, keyframe) pair where the keyframe's depth hits the voxel, with the viewing direction.
- `C(v)`, coverage: mean of `min(1, n/8)` (number of views), `min(1, span/45°)` (angular spread of the views) and the share of frames that should see the voxel and actually return depth there.
- `G(v)`, geometric consistency: the voxel centre is projected into every frame that sees it and compared with the depth there. The G term is the mean rank of two things: the spread of that residual, and the see-through ratio (share of frames whose depth lies more than 3 cm behind the voxel, meaning the space is actually empty).
- `S(v)`, semantic consistency: OneFormer (ADE20K, Swin-L) top-3 class probabilities are projected onto the voxel from every frame and pooled into 12 viewing-direction bins. `S = 1 - normalised entropy` of the pooled distribution.

**Decision.** `priority = mean(rank(1 - C), rank(G))`. The top 15% is flagged as `low_coverage` or `inconsistent`, whichever rank is higher. S is kept out of priority because on room_0 it is anti-correlated with geometric error. The lowest 5% of S is flagged separately as `semantic`.

**View selection.** Flagged voxels are grouped into targets of about 1 m. Each target gets candidate poses by type:

- geometric targets: from a new direction
- semantic targets: away from the most confusing direction
- frontier targets: from free space looking into unknown

There are also grid candidates in free space. Each candidate is ray-cast through the voxel grid and scored on the flagged voxels it would see. Candidates that do not overlap enough with the existing map are dropped, since the SLAM could not register them. Eight views are then picked greedily. The views are rendered, inserted into the frame sequence next to the keyframe they overlap most, and the SLAM is run again.

## Results on Replica room_0

Setup: 204 frames along a 4 m path with D435-like depth noise. The SLAM keeps 52 keyframes.

Assessment of the baseline map (`validate.py`). A voxel is "bad" if its centre is more than 2 cm from the GT mesh, which is 50% of voxels.

| | AUROC |
|---|---|
| priority (C + G) | 0.855 |
| 1 - C only | 0.679 |
| G term only | 0.852 |
| 1 - S, finding voxels whose majority class is wrong (6.7% of voxels) | 0.853 (interior 0.852, within 5 cm of a class boundary 0.790) |

Of the flagged voxels, 90.6% are bad. Of the GT surface that was not reconstructed, 81.8% is labelled unknown and 10.7% wrongly labelled free.

After re-observation with 8 views per strategy (`compare.py`, alignment on the original-path keyframes):

| | baseline | priority | coverage | random |
|---|---|---|---|---|
| accuracy, mean (cm) | 2.20 | 1.73 | 1.86 | 1.84 |
| completeness @ 5 cm | 0.194 | 0.275 | 0.306 | 0.296 |
| F-score @ 5 cm | 0.319 | 0.429 | 0.465 | 0.453 |
| ATE, original path (cm) | 1.77 | 1.62 | 1.70 | 1.57 |
| added keyframe error, median / max (cm) | - | 6.2 / 32.2 | 5.9 / 27.5 | 8.6 / 44.5 |
| baseline-flagged spots: share with error > 2 cm | 0.879 | 0.576 | 0.657 | 0.432 |
| baseline-flagged spots: still flagged | 1 | 0.262 | 0.344 | 0.290 |

All three strategies improve the map. On this one scene, priority does not yet beat the random baseline. Some added views register several centimetres off, and that error goes into the map. More scenes and repeated runs are needed before reading much into the differences.

## Setup

Two environments are used:

- **Habitat-Sim** (`habitat-sim` 0.3.3, conda) for `make_traj.py` and `render_replica.py`.
- **Python 3.10** with `requirements.txt` for everything else. `segment.py` also needs `torch` and `transformers`.

Data: [Replica v1](https://github.com/facebookresearch/Replica-Dataset), with the Habitat files in `<scene>/habitat/`. Not included here.

SLAM: any SLAM can be assessed if its output folder has these files:

| File | Content |
|---|---|
| `camera_poses.txt` | one 4x4 c2w per keyframe (16 numbers per row), SLAM world = first keyframe camera |
| `gt_kf.txt` | TUM rows for the keyframes; the timestamp gives the frame number (timestamp x 30), the pose is used only by validation |
| `combined_pcd.ply` | the map, in SLAM world coordinates |

The experiments here used ma-long, a MapAnything-based submap SLAM with SALAD loop closure and a gtsam pose graph. It is not included. It was run with `--mode rgb+depth+intr --keyframe_disparity 25 --submap_size 16`.

## Usage

```bash
REPLICA=/path/to/replica_v1

# simulation
python sim/make_traj.py --data_root $REPLICA --scene room_0 --out data/room_0_traj.txt
python sim/render_replica.py --data_root $REPLICA --scene room_0 --traj data/room_0_traj.txt \
    --out data/room_0 --depth_noise d435
python sim/render_semantic.py --data_root $REPLICA --scene room_0 --out data/room_0   # GT labels, for checks

# run the SLAM on data/room_0 -> runs/room_0

# assessment
python assess/segment.py --scene data/room_0 --run runs/room_0
python assess/assess.py --run runs/room_0 --scene data/room_0 --out results/assess_room_0
python assess/validate.py --run runs/room_0 --assess results/assess_room_0 \
    --mesh $REPLICA/room_0/mesh.ply --sem_mesh $REPLICA/room_0/habitat/mesh_semantic.ply
python assess/view_quality.py --run runs/room_0 --assess results/assess_room_0 \
    --mesh $REPLICA/room_0/mesh.ply --score priority

# re-observation
python assess/select_views.py --assess results/assess_room_0 --run runs/room_0 \
    --scene data/room_0 --out results/views_room_0 --strategy priority
python sim/render_replica.py --data_root $REPLICA --scene room_0 \
    --traj results/views_room_0/views_priority_gt.txt --out data/views_room_0_priority --depth_noise d435
python sim/merge_views.py --base data/room_0 --views data/views_room_0_priority \
    --views_slam results/views_room_0/views_priority_slam.txt --run runs/room_0 \
    --out data/room_0_plus_priority
# segment the new views, run the SLAM on data/room_0_plus_priority, assess and validate it, then
python assess/compare.py --mesh $REPLICA/room_0/mesh.ply --out results/compare_room_0 \
    --runs baseline:runs/room_0:results/assess_room_0 \
           priority:runs/room_0_plus_priority:results/assess_room_0_plus_priority
```

`--strategy coverage` and `--strategy random` give the two baselines.

## Layout

```
sim/
  replica.py          Habitat setup, camera conventions, TUM I/O
  make_traj.py        limited-view trajectory along a navmesh path
  render_replica.py   RGB-D rendering with colour correction and depth noise
  render_semantic.py  GT class labels by ray-casting mesh_semantic.ply
  merge_views.py      insert rendered views into the frame sequence
assess/
  frames.py           load a SLAM run (poses, depth, labels)
  segment.py          OneFormer top-k class probabilities per keyframe
  assess.py           voxel grid, H/C/G/S, priority, regions
  validate.py         check against the GT mesh
  view_quality.py     3D figure of a score on the map
  select_views.py     re-observation viewpoints
  compare.py          maps before and after re-observation
configs/
  replica_to_ade20k.json   which ADE20K names count as each Replica class
```

## Conventions

- Poses are camera-to-world, OpenCV camera (x right, y down, z forward). TUM files are `timestamp tx ty tz qx qy qz qw`.
- The simulation world frame is the scene's `mesh.ply` frame (z up). The assessment works in the SLAM world frame. Validation maps it to the GT frame with the first keyframe's GT pose. The comparison fits SE(3) on the original-path keyframes instead.
- Habitat renders Replica darker and warmer than the mesh colours, so `render_replica.py` applies a per-channel gain (default 1.82, 2.08, 2.73, fitted on room_0).
