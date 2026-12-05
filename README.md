# Franka-Sim2Sim

**PPO-based Franka reaching, zero-shot transfer from Isaac Lab to MuJoCo, and dynamics domain randomization.**

This project trains a 7-DoF Franka Panda pose-reaching policy in Isaac Lab (PhysX), exports the frozen actor to ONNX, and evaluates it independently in MuJoCo. A controlled reward-shaping study improves reaching success, while mass, inertia and actuator-gain randomization improves robustness under combined dynamics perturbations.

## Results at a glance

| Experiment | Baseline | Improved |
|---|---:|---:|
| Reward shaping (Isaac Lab, seed 2027) | 54.69% | 90.63% |
| Frozen V2 actor (Isaac Lab → MuJoCo, seed 2027) | 90.63% | 92.19% |
| Mean perturbed success (seed 2028) | 67.06% | 80.40% |
| Worst of six perturbed conditions (seed 2028) | 30.86% | 75.78% |

The MuJoCo transfer numbers are for 60 Hz physics and 30 Hz actor control. The small positive transfer delta should not be interpreted as evidence that MuJoCo is superior. DR lowers nominal MuJoCo success from 88.28% to 82.03% on seed 2028, illustrating a nominal-performance/robustness trade-off.

## Method

```mermaid
flowchart LR
    A[Isaac Lab / PhysX] --> B[PPO actor-critic]
    B --> C[Frozen ONNX actor]
    C --> D[Observation and action adapter]
    D --> E[MuJoCo PD control]
    E --> F[Paired robustness evaluation]
    F --> G[Mass / inertia / PD domain randomization]
    G --> B
```

- Observation (32D): relative joint positions (9), relative joint velocities (9), target pose in base frame (7, xyz + wxyz), previous action (7).
- Action (7D): arm position targets `q_target = q_default + 0.5 * action`; fingers remain open. No additional policy learning during transfer.
- Actor: MLP [64, 64], ELU; 32D input and 7D output. Physics at 60 Hz and actor at 30 Hz; 300 Hz MuJoCo physics is a separate sensitivity test.
- Static validation: zero initial observation difference, max first-action difference 1.43e-6, max FK position discrepancy 0.00479 mm and max angular discrepancy 0.03361 deg across 256 saved cases.
- PPO: 4096 environments, 24 steps per rollout, 1000 iterations, 98,304,000 transitions per formal run, training seed 42. Reward shaping modifies fine-position and orientation weights from (0.1, -0.1) to (0.3, -0.3).
- DR: independent per-environment mass and arm PD multipliers sampled uniformly in [0.7, 1.3] at startup; all moving masses and inertia tensors share the mass multiplier, arm Kp/Kd share the PD multiplier. Nominal arm gains are 80/4. Finger gains and force limits remain unchanged.

## Experiments

### 1. Reward shaping

<p align="center">
  <img src="docs/figures/reward_ablation.png" width="480" alt="Reward Shaping Ablation">
</p>

Seed 2026 is the development set; seed 2027 is a separate 256-case evaluation of the three frozen actors. V1 improves final position error but degrades orientation. V2 balances both objectives; full-trajectory position RMSE is not improved over baseline.

### 2. Zero-shot Sim2Sim

<p align="center">
  <img src="docs/figures/sim2sim_transfer.png" width="480" alt="Zero-shot Sim2Sim">
</p>

The same initial joint states, target poses, actor and success criteria are reused across engines. The nominal Menagerie link masses, centers of mass, inertias and collision geometry are retained. The adapter aligns joint order, pose frames, PD gains, force limits, action and observation semantics; coupled fingers are replaced with independent actuators. At 60 Hz, 227 cases succeed in both engines, 5 regress and 9 are repaired. At 300 Hz, success is 91.02%.

### 3. Dynamics robustness

![Robustness comparison](docs/figures/dr_robustness.png)

Seed 2028: 256 paired cases per condition, two policies and seven conditions (3,584 rollout evaluations; not 3,584 independent initial states).

| Condition | Mass / inertia | Arm PD | No additional DR | Combined DR |
|---|---:|---:|---:|---:|
| Nominal | 1.0 | 1.0 | 88.28% | 82.03% |
| Mass low | 0.7 | 1.0 | 78.52% | 79.69% |
| Mass high | 1.3 | 1.0 | 82.42% | 83.20% |
| PD low | 1.0 | 0.7 | 74.61% | 83.59% |
| PD high | 1.0 | 1.3 | 83.59% | 80.47% |
| Combined hard | 1.3 | 0.7 | 30.86% | 79.69% |
| Combined reverse | 0.7 | 1.3 | 52.34% | 75.78% |

Mean and worst-case results exclude nominal. The worst condition changes from combined hard to combined reverse after DR. In combined hard, 127 original failures are repaired and 2 original successes regress.

**Evaluation protocol:** 4 s, 120 policy steps, 5 cm position threshold and 15 degree orientation threshold simultaneously satisfied for at least 15 consecutive steps (0.5 s). Final-hold success is reported separately. A paired bootstrap, when run, resamples case IDs jointly across scenarios and policies; it measures test-case uncertainty for fixed trained actors, not training-seed uncertainty.

## Repository layout

```text
Franka-Sim2Sim/
  scripts/               # training, adapters, evaluation and plots
  configs/               # portable setup instructions / reviewed experiment configs
  docs/figures/           # plots and summary.csv
  docs/media/             # optional selected rollout replays
  assets/mjcf/            # locally fetched Menagerie assets (not vendored)
  checkpoints/            # local trained policies (not committed by default)
  results/                # local raw arrays and metrics; generated files ignored
  requirements-sim2sim.txt
```

## Reproduction

Training and evaluation require the local source scripts and assets. This is a research prototype, not a one-command installation. The original server used Isaac Lab v2.1.0, Isaac Sim 4.5.0, Python 3.10 and RSL-RL 2.3.1. Configure your own local Isaac Sim and USD asset paths; do not reuse machine-specific paths from an exported YAML blindly. The DR training entry was derived from Isaac Lab's RSL-RL train script and may need its local import/source path adjusted for a new installation. Retain upstream attribution and license notices for any redistributed code.

MuJoCo evaluation uses a separate environment (no Isaac Sim or GPU required):

```bash
python3.10 -m venv .sim2sim_env
.sim2sim_env/bin/python -m pip install -r requirements-sim2sim.txt
mkdir -p assets/mjcf
# Fetch only the Franka model; split sparse checkout for older Git versions.
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git assets/mjcf/mujoco_menagerie
cd assets/mjcf/mujoco_menagerie
git sparse-checkout init --cone
git sparse-checkout set franka_emika_panda
git checkout 526cc497b73413ecd990200b926be9357c6e6b26
cd ../../..
```

With checkpoints and evaluation artifacts generated by the training and reference export scripts:

```bash
.sim2sim_env/bin/python scripts/eval_mujoco_dr_compare.py \
  --model reach_dr_v1 --test_set isaaclab_test2028 --num_cases 256 \
  --substeps 2 --mass_scale 1.3 --pd_scale 0.7 \
  --out_dir results/reach_dr_v1/robustness2028/combined_hard
.sim2sim_env/bin/python scripts/plot_results.py
# Optional: replay a selected actual paired rollout, with ffmpeg and EGL available.
MUJOCO_GL=egl .sim2sim_env/bin/python scripts/render_comparison.py
```

The evaluator expects matching Isaac Lab `test_cases.npz` and `trajectories.npz` for each policy/test set and the seed-2027 nominal `isaac_reference.npz`. Raw evaluation data and trained weights are not distributed by default. The plots can be regenerated after local evaluations; `plot_results.py --reported` generates summary previews from recorded counts without raw data.

## Limitations

- Single PPO training seed per configuration. Held-out initial-state and goal samples do not measure variation across independent training runs.
- Reach only, without object manipulation or physical robot deployment; this is Sim2Sim, not Sim2Real.
- Differences include robot inertial models, contact geometry and solver/integration behavior; they are not isolated engine-only effects. Velocity limit enforcement is not identical.
- DR stress-test multipliers are experimental, not hardware-identified uncertainty bounds. The seven conditions are a finite benchmark, not a guarantee over the continuous parameter domain.
- Seed 2027 is independent for reward shaping, then reused for transfer/development; seed 2028 is used for the DR comparison. No claim of out-of-range dynamics generalization is made.

## Acknowledgements

Built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and [ONNX Runtime](https://github.com/microsoft/onnxruntime). Third-party code and assets retain their respective licenses. Review redistribution rights before publishing weights, copied upstream scripts or models.



- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
- [MuJoCo](https://github.com/google-deepmind/mujoco)
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)

The DR training entry point is adapted from Isaac Lab v2.1.0
under the BSD-3-Clause license. See `licenses/IsaacLab-LICENSE`.
