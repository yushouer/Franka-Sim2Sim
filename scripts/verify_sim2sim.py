from pathlib import Path
import mujoco
import numpy as np
import onnxruntime as ort

root = Path(__file__).resolve().parents[1]
result = root / "results/reach_opt_v2/isaaclab_test2027"

cases = np.load(result / "test_cases.npz")
ref = np.load(result / "isaac_reference.npz")
traj = np.load(result / "trajectories.npz")

xml = (
    root / "assets/mjcf/mujoco_menagerie"
    / "franka_emika_panda/scene.xml"
)

model = mujoco.MjModel.from_xml_path(str(xml))
data = mujoco.MjData(model)

# 1. Joint name mapping
joint_names = [
    str(name).removeprefix("panda_")
    for name in cases["joint_names"]
]

joint_ids = np.array([
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in joint_names
])

assert np.all(joint_ids >= 0)

q_ids = model.jnt_qposadr[joint_ids]
dq_ids = model.jnt_dofadr[joint_ids]

base_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "link0"
)
hand_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "hand"
)

assert base_id >= 0 and hand_id >= 0

q_default = cases["default_joint_pos"]
dq_default = cases["default_joint_vel"]

def get_observation(target, previous_action):
    return np.concatenate([
        data.qpos[q_ids] - q_default,
        data.qvel[dq_ids] - dq_default,
        target,
        previous_action,
    ]).astype(np.float32)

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

# 2. ONNX Actor
session = ort.InferenceSession(
    str(root / "checkpoints/reach_opt_v2/policy.onnx"),
    providers=["CPUExecutionProvider"],
)

input_name = session.get_inputs()[0].name

obs_errors = []
action_errors = []
fk_pos_errors = []
fk_rot_errors = []
hand_positions = []
hand_quaternions = []

# 3. Validate all saved cases without stepping physics.
for i in range(len(cases["initial_joint_pos"])):

    mujoco.mj_resetData(model, data)

    data.qpos[q_ids] = cases["initial_joint_pos"][i]
    data.qvel[dq_ids] = cases["initial_joint_vel"][i]

    mujoco.mj_forward(model, data)

    obs = get_observation(
        cases["target_pose_b"][i],
        np.zeros(7, dtype=np.float32),
    )

    ref_obs = cases["initial_observation"][i]
    obs_errors.append(np.abs(obs - ref_obs))

    action = session.run(
        None, {input_name: obs[None, :]}
    )[0][0]

    action_errors.append(
        np.abs(action - traj["actions"][i, 0])
    )

    pos, quat = get_hand_pose()

    hand_positions.append(pos.copy())
    hand_quaternions.append(quat.copy())

    fk_pos_errors.append(
        np.linalg.norm(pos - ref["hand_pos_b"][i])
    )

    fk_rot_errors.append(
        quat_error(quat, ref["hand_quat_b_wxyz"][i])
    )

obs_errors = np.array(obs_errors)
action_errors = np.array(action_errors)
fk_pos_errors = np.array(fk_pos_errors)
fk_rot_errors = np.degrees(fk_rot_errors)

print("\n===== Observation Adapter =====")
print("Joint mapping:", joint_names)
print("Max observation error:", obs_errors.max())
print("Mean observation error:", obs_errors.mean())

print("\n===== First Action Consistency =====")
print("Max action error:", action_errors.max())
print("Mean action error:", action_errors.mean())

print("\n===== FK Consistency =====")
print("Isaac first hand pos:", ref["hand_pos_b"][0])
print("MuJoCo first hand pos:", hand_positions[0])
print("Isaac first hand quat:", ref["hand_quat_b_wxyz"][0])
print("MuJoCo first hand quat:", hand_quaternions[0])

print("Mean position error (mm):", fk_pos_errors.mean()*1000)
print("Max position error (mm):", fk_pos_errors.max()*1000)
print("Mean orientation error (deg):", fk_rot_errors.mean())
print("Max orientation error (deg):", fk_rot_errors.max())

np.savez_compressed(
    result / "sim2sim_alignment.npz",
    observation_errors=obs_errors,
    action_errors=action_errors,
    fk_position_errors_m=fk_pos_errors,
    fk_orientation_errors_deg=fk_rot_errors,
    mujoco_hand_pos_b=np.array(hand_positions),
    mujoco_hand_quat_b=np.array(hand_quaternions),
)

assert obs_errors.max() < 1e-6
assert action_errors.max() < 1e-5

print("\nObservation and action consistency passed.")

if fk_pos_errors.max() < 0.001 and fk_rot_errors.max() < 0.1:
    print("FK alignment passed.")
else:
    print("FK alignment requires investigation.")
