"""Shared Replica v1 / Habitat-Sim helpers.

Conventions:
- World frame is the scene's mesh.ply frame (z up). Habitat renders in this frame, so GT poses
  and the GT mesh line up without a transform.
- The navmesh is y up: world = (x, -z, y), see nav_to_world().
- Poses are camera-to-world, OpenCV camera (x right, y down, z forward), stored in TUM order
  `timestamp tx ty tz qx qy qz qw`.
"""
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

GL_FROM_CV = np.diag([1.0, -1.0, -1.0])  # Habitat cameras use the OpenGL convention


def stage_config(data_root, scene):
    """Path of the replicaSDK stage config, written from replica_stage on first use."""
    hab = os.path.join(data_root, scene, "habitat")
    dst = os.path.join(hab, "replicaSDK_stage.stage_config.json")
    if not os.path.isfile(dst):
        src = os.path.join(hab, "replica_stage.stage_config.json")
        if not os.path.isfile(src):
            raise FileNotFoundError(f"{src} not found; --data_root should point at replica_v1")
        cfg = json.load(open(src))
        cfg.update(up=[0, 1, 0], front=[0, 0, -1], semantic_up=[0, 0, 1], semantic_front=[0, -1, 0])
        with open(dst, "w") as f:
            json.dump(cfg, f, indent=2)
    return dst


def make_sim(data_root, scene, width=640, height=480, hfov=69.0, sensors=("rgb", "depth")):
    """Simulator with one pinhole camera at the agent origin, so the agent state is the camera pose."""
    import habitat_sim

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = stage_config(data_root, scene)
    sim_cfg.gpu_device_id = 0
    types = {"rgb": habitat_sim.SensorType.COLOR, "depth": habitat_sim.SensorType.DEPTH}
    specs = []
    for uuid in sensors:
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type = uuid, types[uuid]
        s.resolution = [height, width]
        s.hfov = hfov
        s.position = [0.0, 0.0, 0.0]  # default is 1.5 m above the agent
        specs.append(s)
    agent_cfg = habitat_sim.agent.AgentConfiguration(sensor_specifications=specs)
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))
    return sim, sim.initialize_agent(0)


def intrinsics(width, height, hfov):
    f = width / 2.0 / np.tan(np.deg2rad(hfov) / 2.0)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])


def nav_to_world(p):
    return np.array([p[0], -p[2], p[1]], dtype=float)


def world_to_nav(p):
    return np.array([p[0], p[2], -p[1]], dtype=np.float32)


def look_c2w(position, yaw, pitch=0.0):
    """OpenCV c2w from a position, yaw about z (0 = +x) and pitch (positive = up)."""
    fwd = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([right, down, fwd], 1)
    c2w[:3, 3] = position
    return c2w


def set_camera(agent, c2w):
    from habitat_sim.utils.common import quat_from_coeffs

    st = agent.get_state()
    st.position = np.asarray(c2w[:3, 3], dtype=np.float32)
    st.rotation = quat_from_coeffs(Rotation.from_matrix(c2w[:3, :3] @ GL_FROM_CV).as_quat())
    agent.set_state(st)


def save_tum(path, stamps, c2ws, frame="mesh.ply world"):
    with open(path, "w") as f:
        f.write(f"# timestamp tx ty tz qx qy qz qw  (c2w, OpenCV camera, {frame} frame)\n")
        for t, T in zip(stamps, c2ws):
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            f.write("%.6f %s %s\n" % (t, " ".join("%.6f" % v for v in T[:3, 3]),
                                      " ".join("%.9f" % v for v in q)))


def load_tum(path):
    rows = np.array([[float(v) for v in ln.split()] for ln in open(path)
                     if ln.strip() and not ln.startswith("#")])
    return rows[:, 0], tum_to_c2w(rows)


def tum_to_c2w(rows):
    """N x 8 TUM rows -> N x 4 x 4 c2w."""
    rows = np.atleast_2d(rows)
    T = np.tile(np.eye(4), (len(rows), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(rows[:, 4:8]).as_matrix()
    T[:, :3, 3] = rows[:, 1:4]
    return T
