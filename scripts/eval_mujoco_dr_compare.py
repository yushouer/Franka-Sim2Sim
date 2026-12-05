import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser()
parser.add_argument("--num_cases", type=int, default=256)
parser.add_argument("--substeps", type=int, default=10)
parser.add_argument("--out_dir", type=str, required=True)
parser.add_argument("--mass_scale", type=float, default=1.0)
parser.add_argument("--pd_scale", type=float, default=1.0)
parser.add_argument(
    "--model",
    type=str,
    choices=["reach_opt_v2", "reach_dr_v1"],
    required=True,
)
parser.add_argument(
    "--test_set",
    type=str,
    default="isaaclab_test2028",
)
args = parser.parse_args()

assert args.mass_scale > 0
assert args.pd_scale > 0

root = Path(__file__).resolve().parents[1]
ref_dir = root / "results" / args.model / args.test_set

cases = np.load(ref_dir / "test_cases.npz")
ref = np.load(
    root / "results/reach_opt_v2/isaaclab_test2027"
    / "isaac_reference.npz"
)

np.testing.assert_array_equal(
    ref["joint_names"], cases["joint_names"]
)
isaac_traj = np.load(ref_dir / "trajectories.npz")
protocol = json.loads((ref_dir / "metrics.json").read_text())

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

control_dt = float(cases["control_dt"])
physics_dt = control_dt / args.substeps
steps = protocol["control_steps"]
hold_steps = protocol["hold_steps"]
pos_threshold = protocol["position_threshold_m"]
rot_threshold = np.radians(protocol["orientation_threshold_deg"])

n = args.num_cases
assert 1 <= n <= len(cases["initial_joint_pos"])
assert args.substeps > 0

q_default = cases["default_joint_pos"]
dq_default = cases["default_joint_vel"]
action_scale = float(cases["action_scale"])

joint_names = [
    str(x).removeprefix("panda_")
    for x in cases["joint_names"]
]

arm_names = [
    str(x).removeprefix("panda_")
    for x in cases["action_joint_names"]
]

arm_indices = np.array([
    joint_names.index(name) for name in arm_names
])

# ==========================================
# 1. Build aligned MJCF without editing source
# ==========================================

asset_dir = (
    root / "assets/mjcf/mujoco_menagerie"
    / "franka_emika_panda"
)

xml = ET.parse(asset_dir / "panda.xml").getroot()
scene = ET.parse(asset_dir / "scene.xml").getroot()

xml.find("compiler").set(
    "meshdir", str(asset_dir / "assets")
)

option = xml.find("option")
option.set("timestep", str(physics_dt))
option.set("integrator", "implicitfast")
option.set("gravity", "0 0 -9.81")

# Retain Menagerie scene assets and floor.
for tag in ["asset", "worldbody"]:
    xml.find(tag).extend(list(scene.find(tag)))

visual = scene.find("visual")
if visual is not None:
    xml.append(visual)

# Remove passive dynamics that differ from Isaac Lab.
for joint in xml.findall(".//worldbody//joint"):
    name = joint.get("name")

    if name in joint_names:
        i = joint_names.index(name)

        joint.set(
            "armature", str(float(ref["joint_armature"][i]))
        )
        joint.set("damping", "0")
        joint.set(
            "frictionloss",
            str(float(ref["joint_friction_coeff"][i]))
        )

# Replace coupled fingers with independent actuators.
for tag in ["tendon", "equality", "keyframe", "actuator"]:
    element = xml.find(tag)
    if element is not None:
        xml.remove(element)

actuators = ET.SubElement(xml, "actuator")

for i, name in enumerate(joint_names):
    kp = float(ref["joint_stiffness"][i])
    kd = float(ref["joint_damping"][i])
    if name in arm_names:
        kp *= args.pd_scale
        kd *= args.pd_scale

    limit = float(ref["joint_effort_limits"][i])

    ET.SubElement(
        actuators,
        "general",
        {
            "name": f"pd_{name}",
            "joint": name,
            "dyntype": "none",
            "gaintype": "fixed",
            "biastype": "affine",
            "gainprm": str(kp),
            "biasprm": f"0 {-kp} {-kd}",
            "ctrllimited": "false",
            "forcelimited": "true",
            "forcerange": f"{-limit} {limit}",
            "gear": "1",
        },
    )

# Dynamics perturbation: moving robot bodies only.
moving_bodies = {
    "link1", "link2", "link3", "link4",
    "link5", "link6", "link7", "hand",
    "left_finger", "right_finger",
}

modified = set()

for body in xml.findall(".//worldbody//body"):
    name = body.get("name")

    if name not in moving_bodies:
        continue

    inertial = body.find("inertial")
    assert inertial is not None, name

    mass = float(inertial.get("mass"))
    inertial.set("mass", str(mass * args.mass_scale))

    found_inertia = False

    for attr in ["diaginertia", "fullinertia"]:
        if attr in inertial.attrib:
            values = [
                float(v) * args.mass_scale
                for v in inertial.get(attr).split()
            ]
            inertial.set(attr, " ".join(map(str, values)))
            found_inertia = True

    assert found_inertia, name
    modified.add(name)

assert modified == moving_bodies

xml_string = ET.tostring(xml, encoding="unicode")

(out_dir / "aligned_model.xml").write_text(xml_string)

model = mujoco.MjModel.from_xml_string(xml_string)
data = mujoco.MjData(model)

assert model.nq == 9
assert model.nv == 9
assert model.nu == 9

# ==========================================
# 2. Joint and actuator mapping
# ==========================================

def get_id(obj_type, name):
    idx = mujoco.mj_name2id(model, obj_type, name)
    assert idx >= 0, name
    return idx

joint_ids = np.array([
    get_id(mujoco.mjtObj.mjOBJ_JOINT, name)
    for name in joint_names
])

q_ids = model.jnt_qposadr[joint_ids]
dq_ids = model.jnt_dofadr[joint_ids]

actuator_ids = np.array([
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"pd_{name}")
    for name in joint_names
])

base_id = get_id(mujoco.mjtObj.mjOBJ_BODY, "link0")
hand_id = get_id(mujoco.mjtObj.mjOBJ_BODY, "hand")

np.testing.assert_allclose(
    model.jnt_range[joint_ids],
    ref["joint_pos_limits"],
    atol=1e-6,
)

# ==========================================
# 3. ONNX policy
# ==========================================

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(root / "checkpoints" / args.model / "policy.onnx"),
    sess_options=options,
    providers=["CPUExecutionProvider"],
)

input_name = session.get_inputs()[0].name

def policy(obs):
    return session.run(
        None, {input_name: obs[None, :]}
    )[0][0]

# ==========================================
# 4. Observation and action adapters
# ==========================================

def get_obs(target, previous_action):
    return np.concatenate([
        data.qpos[q_ids] - q_default,
        data.qvel[dq_ids] - dq_default,
        target,
        previous_action,
    ]).astype(np.float32)

def set_action(action):
    # 7D normalized action -> joint position target
    q_target = q_default.astype(np.float64).copy()

    q_target[arm_indices] += action_scale * action

    # Fingers remain at their default open positions.
    data.ctrl[actuator_ids] = q_target

    return q_target

def get_hand_pose():
    base_rot = data.xmat[base_id].reshape(3, 3)

    pos = base_rot.T @ (
        data.xpos[hand_id] - data.xpos[base_id]
    )

    quat_inv = data.xquat[base_id].copy()
    quat_inv[1:] *= -1

    quat = np.zeros(4)

    mujoco.mju_mulQuat(
        quat, quat_inv, data.xquat[hand_id]
    )

    return pos, quat

def quat_error(q1, q2):
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)

    dot = np.clip(abs(np.dot(q1, q2)), 0, 1)

    return 2 * np.arccos(dot)

# ==========================================
# 5. Evaluation buffers
# ==========================================

pos_hist = np.zeros((n, steps))
rot_hist = np.zeros((n, steps))

action_hist = np.zeros((n, steps, 7))
q_hist = np.zeros((n, steps, 9))
dq_hist = np.zeros((n, steps, 9))
target_hist = np.zeros((n, steps, 9))
hand_hist = np.zeros((n, steps, 7))
force_hist = np.zeros((n, steps, 9))

success = np.zeros(n, dtype=bool)
final_success = np.zeros(n, dtype=bool)
success_time = np.full(n, np.nan)

print("\n===== MuJoCo Aligned Configuration =====")
print("nq:", model.nq)
print("nv:", model.nv)
print("nu:", model.nu)
print("Physics dt:", physics_dt)
print("Physics Hz:", 1 / physics_dt)
print("Control Hz:", 1 / control_dt)
print("Substeps:", args.substeps)
print("Kp:", model.actuator_gainprm[:, 0])
print("Kd:", -model.actuator_biasprm[:, 2])
print("Mass scale:", args.mass_scale)
print("PD scale:", args.pd_scale)
print("Body masses:", model.body_mass)
print("Armature:", model.dof_armature)
print("Passive damping:", model.dof_damping)
print("Force limits:\n", model.actuator_forcerange)

# ==========================================
# 6. Zero-shot closed-loop evaluation
# ==========================================

for i in range(n):

    mujoco.mj_resetData(model, data)

    data.qpos[q_ids] = cases["initial_joint_pos"][i]
    data.qvel[dq_ids] = cases["initial_joint_vel"][i]

    data.ctrl[actuator_ids] = q_default

    target = cases["target_pose_b"][i]
    previous_action = np.zeros(7, dtype=np.float32)

    mujoco.mj_forward(model, data)

    obs = get_obs(target, previous_action)

    np.testing.assert_allclose(
        obs,
        cases["initial_observation"][i],
        atol=1e-6,
        rtol=0,
    )

    streak = 0

    for step in range(steps):

        # Policy inference at 30 Hz.
        action = policy(obs)

        assert np.isfinite(action).all()

        if step == 0:
            np.testing.assert_allclose(
                action,
                isaac_traj["actions"][i, 0],
                atol=1e-5,
                rtol=1e-5,
            )

        q_target = set_action(action)

        # Hold the position command during physics substeps.
        for _ in range(args.substeps):
            mujoco.mj_step(model, data)

        # Refresh Cartesian poses using updated qpos.
        mujoco.mj_forward(model, data)

        expected_time = (step + 1) * control_dt

        if abs(data.time - expected_time) > 1e-8:
            raise RuntimeError(
                f"Unexpected simulation reset: case={i}, step={step}"
            )

        if not (
            np.isfinite(data.qpos).all()
            and np.isfinite(data.qvel).all()
            and np.isfinite(data.qacc).all()
        ):
            raise RuntimeError(
                f"Non-finite physics: case={i}, step={step}"
            )

        for warning in [
            mujoco.mjtWarning.mjWARN_BADQPOS,
            mujoco.mjtWarning.mjWARN_BADQVEL,
            mujoco.mjtWarning.mjWARN_BADQACC,
            mujoco.mjtWarning.mjWARN_BADCTRL,
        ]:
            if data.warning[int(warning)].number:
                raise RuntimeError(
                    f"Physics warning {warning}: "
                    f"case={i}, step={step}"
                )

        # Pose tracking error in robot base frame.
        hand_pos, hand_quat = get_hand_pose()

        pos_error = np.linalg.norm(
            hand_pos - target[:3]
        )

        rot_error = quat_error(
            hand_quat, target[3:7]
        )

        pos_hist[i, step] = pos_error
        rot_hist[i, step] = rot_error

        action_hist[i, step] = action
        q_hist[i, step] = data.qpos[q_ids]
        dq_hist[i, step] = data.qvel[dq_ids]
        target_hist[i, step] = q_target
        hand_hist[i, step] = np.r_[hand_pos, hand_quat]
        force_hist[i, step] = data.actuator_force[actuator_ids]

        reached = (
            pos_error < pos_threshold
            and rot_error < rot_threshold
        )

        streak = streak + 1 if reached else 0

        if streak >= hold_steps and not success[i]:
            success[i] = True
            success_time[i] = (step + 1) * control_dt

        previous_action = action.copy()
        obs = get_obs(target, previous_action)

    final_success[i] = streak >= hold_steps

    if (i + 1) % 16 == 0 or i + 1 == n:
        print(
            f"Case {i+1:3d}/{n} | "
            f"Success: {success[:i+1].mean()*100:.2f}% | "
            f"Final Pos: {pos_hist[:i+1,-1].mean()*100:.2f} cm | "
            f"Final Rot: "
            f"{np.degrees(rot_hist[:i+1,-1].mean()):.2f} deg"
        )

# ==========================================
# 7. Metrics and paired comparison
# ==========================================

isaac_success = isaac_traj["success"][:n].astype(bool)

metrics = {
    "model": args.model,
    "test_set": args.test_set,
    "seed": int(cases["seed"]),
    "num_cases": n,
    "duration_s": steps * control_dt,
    "control_steps": steps,
    "mass_scale": args.mass_scale,
    "pd_scale": args.pd_scale,
    "physics_hz": 1 / physics_dt,
    "control_hz": 1 / control_dt,
    "position_threshold_m": pos_threshold,
    "orientation_threshold_deg": float(np.degrees(rot_threshold)),
    "hold_steps": hold_steps,
    "success_count": int(success.sum()),
    "success_rate_percent": float(success.mean()*100),
    "final_hold_success_rate_percent":
        float(final_success.mean()*100),
    "mean_position_error_cm":
        float(pos_hist.mean()*100),
    "position_rmse_cm":
        float(np.sqrt(np.mean(pos_hist**2))*100),
    "mean_orientation_error_deg":
        float(np.degrees(rot_hist.mean())),
    "final_position_error_cm":
        float(pos_hist[:, -1].mean()*100),
    "final_orientation_error_deg":
        float(np.degrees(rot_hist[:, -1].mean())),
    "mean_success_confirmation_time_s":
        float(np.nanmean(success_time)) if success.any() else None,
    "isaaclab_success_rate_percent":
        float(isaac_success.mean()*100),
    "transfer_delta_pp":
        float((success.mean()-isaac_success.mean())*100),
    "both_success":
        int((isaac_success & success).sum()),
    "both_failed":
        int((~isaac_success & ~success).sum()),
    "transfer_regressed":
        int((isaac_success & ~success).sum()),
    "transfer_repaired":
        int((~isaac_success & success).sum()),
}

np.savez_compressed(
    out_dir / "trajectories.npz",
    case_ids=np.arange(n),
    position_error_m=pos_hist,
    orientation_error_rad=rot_hist,
    actions=action_hist,
    joint_pos=q_hist,
    joint_vel=dq_hist,
    joint_target=target_hist,
    hand_pose_b=hand_hist,
    actuator_force=force_hist,
    success=success,
    final_success=final_success,
    first_success_time_s=success_time,
)

(out_dir / "metrics.json").write_text(
    json.dumps(metrics, indent=4)
)

print("\n===== Final evaluation results =====")
print(json.dumps(metrics, indent=4))

print("\nSaved to:", out_dir)
