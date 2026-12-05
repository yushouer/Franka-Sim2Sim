import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]

scenarios = [
    "nominal",
    "mass_low",
    "mass_high",
    "pd_low",
    "pd_high",
    "combined_hard",
    "combined_reverse",
]

a_root = root / "results/reach_opt_v2/robustness2028"
b_root = root / "results/reach_dr_v1/robustness2028"

a_rates = []
b_rates = []

print(
    f"{'Scenario':<20}"
    f"{'No DR':>10}"
    f"{'DR':>10}"
    f"{'Delta(pp)':>12}"
    f"{'Repaired':>10}"
    f"{'Regressed':>12}"
)

for name in scenarios:
    a = json.loads(
        (a_root / name / "metrics.json").read_text()
    )
    b = json.loads(
        (b_root / name / "metrics.json").read_text()
    )

    for key in [
        "seed", "num_cases", "mass_scale", "pd_scale",
        "physics_hz", "control_hz", "control_steps",
        "hold_steps", "position_threshold_m",
        "orientation_threshold_deg",
    ]:
        assert a[key] == b[key], (name, key)

    ta = np.load(a_root / name / "trajectories.npz")
    tb = np.load(b_root / name / "trajectories.npz")

    assert np.array_equal(
        ta["case_ids"], tb["case_ids"]
    )

    sa = ta["success"].astype(bool)
    sb = tb["success"].astype(bool)

    repaired = int((~sa & sb).sum())
    regressed = int((sa & ~sb).sum())

    ra = a["success_rate_percent"]
    rb = b["success_rate_percent"]

    print(
        f"{name:<20}"
        f"{ra:>9.2f}%"
        f"{rb:>9.2f}%"
        f"{rb-ra:>12.2f}"
        f"{repaired:>10}"
        f"{regressed:>12}"
    )

    if name != "nominal":
        a_rates.append(ra)
        b_rates.append(rb)

print("\n===== Robustness Summary =====")

print(f"No DR mean: {np.mean(a_rates):.2f}%")
print(f"DR mean:    {np.mean(b_rates):.2f}%")
print(f"Mean delta: {np.mean(b_rates)-np.mean(a_rates):+.2f} pp")

print(f"\nNo DR worst: {np.min(a_rates):.2f}%")
print(f"DR worst:    {np.min(b_rates):.2f}%")
print(f"Worst delta: {np.min(b_rates)-np.min(a_rates):+.2f} pp")
