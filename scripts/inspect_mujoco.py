from pathlib import Path
import mujoco
import numpy as np

root = Path(__file__).resolve().parents[1]

xml = (
    root / "assets/mjcf/mujoco_menagerie"
    / "franka_emika_panda/scene.xml"
)

model = mujoco.MjModel.from_xml_path(str(xml))
data = mujoco.MjData(model)

print("\n===== MuJoCo Model =====")
print("nq:", model.nq)
print("nv:", model.nv)
print("nu:", model.nu)
print("Physics dt:", model.opt.timestep)
print("Gravity:", model.opt.gravity)

print("\n===== Joints =====")

for i in range(model.njnt):
    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_JOINT, i
    )

    print(
        name,
        "qpos_id:", model.jnt_qposadr[i],
        "qvel_id:", model.jnt_dofadr[i],
        "range:", model.jnt_range[i],
        "damping:", model.dof_damping[model.jnt_dofadr[i]],
        "armature:", model.dof_armature[model.jnt_dofadr[i]],
    )

print("\n===== Bodies =====")

for i in range(model.nbody):
    print(
        i,
        mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, i
        ),
        "mass:", model.body_mass[i],
    )

print("\n===== Actuators =====")

for i in range(model.nu):
    print(
        mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, i
        ),
        "gain:", model.actuator_gainprm[i, :3],
        "bias:", model.actuator_biasprm[i, :3],
        "gear:", model.actuator_gear[i],
        "ctrlrange:", model.actuator_ctrlrange[i],
        "forcerange:", model.actuator_forcerange[i],
    )

print("\n===== Physics Smoke Test =====")

if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)
else:
    mujoco.mj_resetData(model, data)

mujoco.mj_forward(model, data)

for _ in range(100):
    mujoco.mj_step(model, data)

assert np.isfinite(data.qpos).all()
assert np.isfinite(data.qvel).all()

print("Simulation time:", data.time)
print("Joint positions:", data.qpos)
print("Physics smoke test passed.")
