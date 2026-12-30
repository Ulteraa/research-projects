#!/usr/bin/env python3
"""A0: camera pictures for the official low-dimensional demonstrations, and an audit of the simulator.
Every stored simulator state is set again. The simulator's own numbers are compared with the stored observations, and the cameras are rendered at 84 x 84 pixels.
Usage: MUJOCO_GL=egl ARM_DATA=<folder with lift_low_dim.hdf5, can_low_dim.hdf5> ARM_WORK=<folder> a0_render.py <lift|can> [demos]
Writes $ARM_WORK/<task>_images.npz (upright pictures, like RoboMimic) and out/a0_<task>.json."""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import h5py, numpy as np
import robosuite as suite
H = os.path.dirname(os.path.abspath(__file__)); D, W = os.environ["ARM_DATA"], os.environ["ARM_WORK"]
ENV = dict(lift=("Lift", ["agentview"]), can=("PickPlaceCan", ["agentview", "robot0_eye_in_hand"]))
KEYS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos", "robot0_joint_vel", "robot0_gripper_qvel", "object"]


def make(task, images=True, seed=0, sensor=True):
    """images: a renderer exists; sensor=False: the camera is not an observation (much faster), the caller renders with picture()."""
    n, c = ENV[task]
    return suite.make(n, robots="Panda", has_renderer=False, has_offscreen_renderer=images, use_camera_obs=images and sensor, use_object_obs=True, reward_shaping=False, control_freq=20, ignore_done=True, camera_names=c, camera_heights=84, camera_widths=84, seed=seed)


def picture(env, camera): return env.sim.render(width=84, height=84, camera_name=camera)


def put(env, xml, state):
    """Set a stored start: the scene of this demonstration and its flattened simulator state."""
    if xml is not None: env.reset_from_xml_string(env.edit_model_xml(xml)); env.sim.reset()
    env.sim.set_state_from_flattened(state); env.sim.forward(); return env._get_observations(force_update=True)


if __name__ == "__main__":
    t = sys.argv[1]; f = h5py.File(f"{D}/{t}_low_dim.hdf5")["data"]; demos = sorted(f, key=lambda k: int(k[5:]))[: int(sys.argv[2]) if len(sys.argv) > 2 else None]; env = make(t); env.reset(); cams = ENV[t][1]; I = {c: [] for c in cams}; L = {c: [] for c in cams}; E = {k: [] for k in KEYS}; R = []; t0 = time.time()
    for i, d in enumerate(demos):
        g = f[d]; S = g["states"][:]; A = g["actions"][:]
        for k in range(len(S)):
            o = put(env, g.attrs["model_file"] if k == 0 else None, S[k])
            for c in cams: I[c].append(o[c + "_image"][::-1].astype(np.uint8))
            for q in KEYS: E[q].append(np.abs(np.asarray(o["object-state" if q == "object" else q]).reshape(-1) - g["obs"][q][k]).max())
        o, r, _, _ = env.step(A[-1]); R.append([float(r), float(g["rewards"][-1])])
        for c in cams: L[c].append(o[c + "_image"][::-1].astype(np.uint8))
        if i in (0, 9, 49, 99, 199): print(t, i + 1, "demos", round(time.time() - t0), "s", {k: float(np.max(v)) for k, v in E.items()}, flush=True)
    np.savez_compressed(f"{W}/{t}_images.npz", **{c: np.stack(I[c]) for c in cams}, **{c + "_last": np.stack(L[c]) for c in cams})
    out = dict(task=t, demos=len(demos), frames=len(E["object"]), largest_difference={k: float(np.max(v)) for k, v in E.items()}, median_difference={k: float(np.median(v)) for k, v in E.items()}, share_over_001={k: float(np.mean(np.array(v) > 0.01)) for k, v in E.items()}, reward_equal=float(np.mean([a == b for a, b in R])))
    json.dump(out, open(f"{H}/out/a0_{t}.json", "w"), indent=1); print(out)
