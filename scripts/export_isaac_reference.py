import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

launcher = AppLauncher(args)
simulation_app = launcher.app

import gymnasium as gym
import numpy as np
import torch
import isaaclab_tasks

from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.math import (
    subtract_frame_transforms,
    convert_quat,
)

root = Path(__file__).resolve().parents[1]
result = root / "results/reach_opt_v2/isaaclab_test2027"

def npy(x):
    return x.detach().cpu().numpy().copy()

def main():
    cases = np.load(result / "test_cases.npz")
    n = len(cases["initial_joint_pos"])

    task = "Isaac-Reach-Franka-Play-v0"

    cfg = parse_env_cfg(
        task,
        device=args.device,
        num_envs=n,
    )

    cfg.seed = 2027
    cfg.observations.policy.enable_corruption = False
    cfg.commands.ee_pose.debug_vis = False
    cfg.commands.ee_pose.resampling_time_range = (14.0, 14.0)
    cfg.episode_length_s = 14.0

    env = gym.make(task, cfg=cfg)

    try:
        base = env.unwrapped
        robot = base.scene["robot"]

        env.reset(seed=2027)

        assert list(robot.joint_names) == list(cases["joint_names"])

        # Explicitly restore the saved test states.
        q = torch.as_tensor(
            cases["initial_joint_pos"],
            device=base.device,
        )
        dq = torch.as_tensor(
            cases["initial_joint_vel"],
            device=base.device,
        )

        robot.write_joint_state_to_sim(q, dq)
        base.sim.forward()

        view = robot.root_physx_view

        np.testing.assert_allclose(
            npy(view.get_dof_positions()),
            cases["initial_joint_pos"],
            atol=1e-6,
            rtol=0,
        )

        # Read current PhysX link transforms.
        root_pose = view.get_root_transforms()
        link_pose = view.get_link_transforms()

        hand_id = robot.find_bodies("panda_hand")[0][0]
        hand_pose = link_pose[:, hand_id]

        pos_b, quat_b = subtract_frame_transforms(
            root_pose[:, :3],
            convert_quat(root_pose[:, 3:7], to="wxyz"),
            hand_pose[:, :3],
            convert_quat(hand_pose[:, 3:7], to="wxyz"),
        )

        payload = {
            "joint_names": np.array(robot.joint_names),
            "body_names": np.array(robot.body_names),
            "joint_pos": npy(q),
            "hand_pos_b": npy(pos_b),
            "hand_quat_b_wxyz": npy(quat_b),
        }

        print("\n===== Isaac Lab Physics Parameters =====")
        print("Disable gravity:",
              cfg.scene.robot.spawn.rigid_props.disable_gravity)

        for name in [
            "joint_stiffness",
            "joint_damping",
            "joint_armature",
            "joint_friction_coeff",
            "joint_pos_limits",
            "joint_vel_limits",
            "joint_effort_limits",
            "default_mass",
            "default_inertia",
        ]:
            value = npy(getattr(robot.data, name)[0])
            payload[name] = value

            print(f"\n{name}:")
            print(value)

        np.savez_compressed(
            result / "isaac_reference.npz",
            **payload,
        )

        print("\n===== FK Reference =====")
        print("Cases:", n)
        print("First hand position:", payload["hand_pos_b"][0])
        print("First hand quaternion:", payload["hand_quat_b_wxyz"][0])
        print("Reference export passed.")

    finally:
        env.close()

try:
    main()
finally:
    simulation_app.close()
