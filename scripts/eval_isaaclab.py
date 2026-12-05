import argparse
from pathlib import Path
import json
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--duration", type=float, default=4.0)
parser.add_argument("--pos_threshold", type=float, default=0.05)
parser.add_argument("--rot_threshold", type=float, default=15.0)
parser.add_argument("--hold_time", type=float, default=0.5)
parser.add_argument("--policy", type=str, required=True)
parser.add_argument("--out_dir", type=str, required=True)

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
import isaaclab_tasks

from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.math import (
    combine_frame_transforms,
    compute_pose_error,
)

def to_numpy(x):
    return x.detach().cpu().numpy().copy()

def main():
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Environment configuration
    task = "Isaac-Reach-Franka-Play-v0"

    cfg = parse_env_cfg(
        task,
        device=args.device,
        num_envs=args.num_envs,
    )

    cfg.seed = args.seed
    cfg.observations.policy.enable_corruption = False
    cfg.commands.ee_pose.debug_vis = False

    # Prevent command resampling and automatic reset
    # during the evaluation window.
    cfg.commands.ee_pose.resampling_time_range = (
        args.duration + 10.0,
        args.duration + 10.0,
    )
    cfg.episode_length_s = args.duration + 10.0

    env = gym.make(task, cfg=cfg)
    base = env.unwrapped

    try:
        robot = base.scene["robot"]
        device = base.device

        dt = base.step_dt
        steps = round(args.duration / dt)
        hold_steps = math.ceil(args.hold_time / dt)
        rot_threshold = math.radians(args.rot_threshold)

        assert 1 <= hold_steps <= steps

        # 2. Load deterministic TorchScript actor
        policy = torch.jit.load(
            args.policy,
            map_location=device,
        )
        policy.eval()

        obs, _ = env.reset(seed=args.seed)

        assert obs["policy"].shape == (args.num_envs, 32)

        body_id = robot.find_bodies("panda_hand")[0][0]

        arm_cfg = cfg.actions.arm_action
        _, action_joint_names = robot.find_joints(
            arm_cfg.joint_names,
            preserve_order=arm_cfg.preserve_order,
        )

        # 3. Save initial states and fixed commands
        target = base.command_manager.get_command(
            "ee_pose"
        ).clone()

        samples = {
            "joint_names": np.array(robot.joint_names),
            "action_joint_names": np.array(action_joint_names),
            "initial_joint_pos": to_numpy(robot.data.joint_pos),
            "initial_joint_vel": to_numpy(robot.data.joint_vel),
            "default_joint_pos": to_numpy(
                robot.data.default_joint_pos[0]
            ),
            "default_joint_vel": to_numpy(
                robot.data.default_joint_vel[0]
            ),
            "target_pose_b": to_numpy(target),
            "initial_observation": to_numpy(obs["policy"]),
            "initial_root_pos": to_numpy(
                robot.data.root_pos_w - base.scene.env_origins
            ),
            "initial_root_quat_wxyz": to_numpy(
                robot.data.root_quat_w
            ),
            "control_dt": dt,
            "physics_dt": base.physics_dt,
            "action_scale": 0.5,
            "seed": args.seed,
        }

        np.savez_compressed(
            out_dir / "test_cases.npz",
            **samples,
        )

        print("\n===== Evaluation configuration =====")
        print("Observation shape:", obs["policy"].shape)
        print("Joint names:", robot.joint_names)
        print("Action joint names:", action_joint_names)
        print("Default joint positions:",
              samples["default_joint_pos"])
        print("Control dt:", dt)
        print("Physics dt:", base.physics_dt)
        print("Evaluation steps:", steps)
        print("Hold steps:", hold_steps)

        # 4. Evaluation buffers
        pos_history = []
        rot_history = []
        action_history = []

        streak = torch.zeros(
            args.num_envs,
            dtype=torch.long,
            device=device,
        )

        success = torch.zeros(
            args.num_envs,
            dtype=torch.bool,
            device=device,
        )

        first_success_time = torch.full(
            (args.num_envs,),
            float("nan"),
            device=device,
        )

        # 5. Closed-loop deterministic inference
        with torch.no_grad():
            for step in range(steps):

                action = policy(obs["policy"])

                assert action.shape == (args.num_envs, 7)

                if not torch.isfinite(action).all():
                    raise RuntimeError("Non-finite policy action")

                obs, _, terminated, truncated, _ = env.step(action)

                if (terminated | truncated).any():
                    raise RuntimeError("Unexpected environment reset")

                current_target = base.command_manager.get_command(
                    "ee_pose"
                )

                if not torch.equal(current_target, target):
                    raise RuntimeError("Target changed during evaluation")

                target_pos_w, target_quat_w = combine_frame_transforms(
                    robot.data.root_pos_w,
                    robot.data.root_quat_w,
                    target[:, :3],
                    target[:, 3:7],
                )

                ee_state = robot.data.body_state_w[:, body_id]

                pos_error, rot_error = compute_pose_error(
                    target_pos_w,
                    target_quat_w,
                    ee_state[:, :3],
                    ee_state[:, 3:7],
                )

                pos_error = torch.linalg.norm(pos_error, dim=-1)
                rot_error = torch.linalg.norm(rot_error, dim=-1)

                if not (
                    torch.isfinite(pos_error).all()
                    and torch.isfinite(rot_error).all()
                ):
                    raise RuntimeError("Non-finite pose error")

                pos_history.append(to_numpy(pos_error))
                rot_history.append(to_numpy(rot_error))
                action_history.append(to_numpy(action))

                reached = (
                    (pos_error < args.pos_threshold)
                    & (rot_error < rot_threshold)
                )

                streak = torch.where(
                    reached,
                    streak + 1,
                    torch.zeros_like(streak),
                )

                confirmed = streak >= hold_steps
                new_success = confirmed & ~success

                first_success_time[new_success] = (step + 1) * dt
                success |= confirmed

                if (step + 1) % 30 == 0 or step + 1 == steps:
                    print(
                        f"Step {step+1:3d}/{steps} | "
                        f"Pos: {pos_error.mean().item()*100:.2f} cm | "
                        f"Rot: {rot_error.mean().item()*180/math.pi:.2f} deg | "
                        f"Success: {success.float().mean().item()*100:.2f}%"
                    )

        # 6. Aggregate metrics
        pos = np.stack(pos_history, axis=1)
        rot = np.stack(rot_history, axis=1)

        success_np = to_numpy(success)
        success_time = to_numpy(first_success_time)

        metrics = {
            "seed": args.seed,
            "num_cases": args.num_envs,
            "duration_s": args.duration,
            "control_steps": steps,
            "position_threshold_m": args.pos_threshold,
            "orientation_threshold_deg": args.rot_threshold,
            "hold_steps": hold_steps,
            "success_count": int(success_np.sum()),
            "success_rate_percent": float(success_np.mean()*100),
            "final_hold_success_rate_percent": float(
                to_numpy(streak >= hold_steps).mean()*100
            ),
            "mean_position_error_cm": float(pos.mean()*100),
            "position_rmse_cm": float(
                np.sqrt(np.mean(pos**2))*100
            ),
            "mean_orientation_error_deg": float(
                np.degrees(rot.mean())
            ),
            "final_position_error_cm": float(pos[:, -1].mean()*100),
            "final_orientation_error_deg": float(
                np.degrees(rot[:, -1].mean())
            ),
            "mean_success_confirmation_time_s": (
                float(np.nanmean(success_time))
                if success_np.any() else None
            ),
        }

        np.savez_compressed(
            out_dir / "trajectories.npz",
            position_error_m=pos,
            orientation_error_rad=rot,
            actions=np.stack(action_history, axis=1),
            success=success_np,
            first_success_time_s=success_time,
        )

        with open(out_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)

        print("\n===== Final evaluation results =====")
        print(json.dumps(metrics, indent=4))
        print("\nSaved to:", out_dir)

    finally:
        env.close()

if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
