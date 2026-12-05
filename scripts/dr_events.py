import torch
from isaaclab.actuators import ImplicitActuator


def randomize_franka_dynamics(
    env,
    env_ids,
    mass_range=(0.7, 1.3),
    pd_range=(0.7, 1.3),
):
    robot = env.scene["robot"]
    view = robot.root_physx_view
    n = env.scene.num_envs

    # Startup event: randomize all parallel environments.
    if env_ids is not None:
        assert len(env_ids) == n

    ids = torch.arange(n, dtype=torch.long, device="cpu")

    # Independent, reproducible randomization stream.
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(env.cfg.seed) + 10000)

    mass_scale = torch.empty(n, 1).uniform_(
        *mass_range, generator=generator
    )

    pd_scale = torch.empty(n, 1).uniform_(
        *pd_range, generator=generator
    )

    # ==========================================
    # 1. Mass and inertia randomization
    # ==========================================

    body_ids = [
        i for i, name in enumerate(robot.body_names)
        if name != "panda_link0"
    ]

    assert "panda_link0" in robot.body_names
    assert len(body_ids) == 10

    masses = robot.data.default_mass.cpu().clone()
    inertias = robot.data.default_inertia.cpu().clone()

    masses[:, body_ids] *= mass_scale

    inertias[:, body_ids, :] *= mass_scale.unsqueeze(-1)

    view.set_masses(masses, ids)
    view.set_inertias(inertias, ids)

    # ==========================================
    # 2. PD gain randomization
    # ==========================================

    arm_ids = [
        robot.joint_names.index(f"panda_joint{i}")
        for i in range(1, 8)
    ]

    # Read actual configured gains, not USD defaults.
    kp = robot.data.joint_stiffness.clone()
    kd = robot.data.joint_damping.clone()

    torch.testing.assert_close(
        kp[:, arm_ids],
        torch.full_like(kp[:, arm_ids], 80.0),
    )

    torch.testing.assert_close(
        kd[:, arm_ids],
        torch.full_like(kd[:, arm_ids], 4.0),
    )

    kp[:, arm_ids] *= pd_scale.to(robot.device)
    kd[:, arm_ids] *= pd_scale.to(robot.device)

    # Synchronize actuator model buffers.
    for actuator in robot.actuators.values():
        assert isinstance(actuator, ImplicitActuator)

        jids = actuator.joint_indices

        actuator.stiffness[:] = kp[:, jids]
        actuator.damping[:] = kd[:, jids]

    # Write actual PhysX parameters.
    robot.write_joint_stiffness_to_sim(kp)
    robot.write_joint_damping_to_sim(kd)

    # ==========================================
    # 3. Verify actual physics properties
    # ==========================================

    actual_mass = view.get_masses().cpu()
    actual_inertia = view.get_inertias().cpu()
    actual_kp = view.get_dof_stiffnesses().cpu()
    actual_kd = view.get_dof_dampings().cpu()

    torch.testing.assert_close(
        actual_mass, masses,
        atol=1e-5, rtol=1e-5,
    )

    torch.testing.assert_close(
        actual_inertia, inertias,
        atol=1e-6, rtol=1e-5,
    )

    torch.testing.assert_close(
        actual_kp, kp.cpu(),
        atol=1e-4, rtol=1e-5,
    )

    torch.testing.assert_close(
        actual_kd, kd.cpu(),
        atol=1e-4, rtol=1e-5,
    )

    # Store sampled parameters for reproducibility.
    env.dr_samples = {
        "mass_scale": mass_scale.numpy(),
        "pd_scale": pd_scale.numpy(),
        "mass": actual_mass.numpy(),
        "stiffness": actual_kp.numpy(),
        "damping": actual_kd.numpy(),
    }

    print("\n===== Domain Randomization Verification =====")

    print("Randomized bodies:",
          [robot.body_names[i] for i in body_ids])

    print("Mass scale:",
          mass_scale.min().item(),
          mass_scale.max().item())

    print("PD scale:",
          pd_scale.min().item(),
          pd_scale.max().item())

    print("Arm Kp:",
          actual_kp[:, arm_ids].min().item(),
          actual_kp[:, arm_ids].max().item())

    print("Arm Kd:",
          actual_kd[:, arm_ids].min().item(),
          actual_kd[:, arm_ids].max().item())

    print("PhysX readback verification passed.")
