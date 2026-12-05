from pathlib import Path
import numpy as np
import onnxruntime as ort

root = Path(__file__).resolve().parents[1]

policy_path = root / "checkpoints/reach_opt_v2/policy.onnx"

eval_dir = root / "results/reach_opt_v2/isaaclab_test2027"

cases = np.load(eval_dir / "test_cases.npz")
traj = np.load(eval_dir / "trajectories.npz")

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(policy_path),
    sess_options=options,
    providers=["CPUExecutionProvider"],
)

inp = session.get_inputs()[0]
out = session.get_outputs()[0]

print("\n===== ONNX Policy =====")
print("Input:", inp.name, inp.shape)
print("Output:", out.name, out.shape)

obs = cases["initial_observation"].astype(np.float32)
ref_actions = traj["actions"][:, 0, :]

actions = np.concatenate([
    session.run(None, {
        inp.name: obs[i:i+1]
    })[0]
    for i in range(len(obs))
], axis=0)

error = np.abs(actions - ref_actions)

print("\n===== Policy Consistency =====")
print("Observation shape:", obs.shape)
print("Action shape:", actions.shape)

print("ONNX action:", actions[0])
print("Isaac Lab action:", ref_actions[0])

print("Max absolute error:", error.max())
print("Mean absolute error:", error.mean())

np.testing.assert_allclose(
    actions,
    ref_actions,
    atol=1e-5,
    rtol=1e-5,
)

print("ONNX policy consistency passed.")
