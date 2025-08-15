import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import bootstrap

# -------------------
# CONFIG
# -------------------
experiment_dirs = [
        # "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/docking/docking_cem",
        # "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/docking/docking_dv3",
        # "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/docking/docking_dvfd",
        "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/3dof_inspection/inspection_cem",
        "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/3dof_inspection/inspection-3dof_dv3",
        "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/3dof_inspection/inspection-3dof_dvfd",
]

plot_columns = [
    "Scalar Reward",
    "DeltaV",
    "Success",

    "Inspected Points"

    # "Component Rewards.distance_pivot_reward",
    # "Component Rewards.docking_success_reward",
    # "Component Rewards.velocity_constraint",
    # "Component Rewards.timeout_reward",
    # "Component Rewards.timeout",
    # "Component Rewards.out_of_bounds",
    # "Component Rewards.out_of_bounds_reward",
    # "Component Rewards.velocity_constraint_reward",
    # "Component Rewards.delta_v",
    # "Component Rewards.crash",
    # "Component Rewards.distance_pivot",
    # "Component Rewards.delta_v_reward",
    # "Component Rewards.success",
]  # only these will be processed

output_dir = "plots"
os.makedirs(output_dir, exist_ok=True)


# -------------------
# HELPERS
# -------------------

def interquartile_mean(data):
    """Compute the interquartile mean of a 1D array."""
    data = np.sort(data)
    q1, q3 = np.percentile(data, [25, 75])
    trimmed = data[(data >= q1) & (data <= q3)]
    if len(trimmed) == 0:
        return np.nan
    return trimmed.mean()


def bootstrap_ci(data, n_resamples=1000, alpha=0.05):
    """Return 95% bootstrap confidence interval of the mean."""
    if len(data) < 2:
        return (np.nan, np.nan)
    res = bootstrap((data,), np.mean, n_resamples=n_resamples, method="basic", confidence_level=1-alpha)
    return res.confidence_interval.low, res.confidence_interval.high


# -------------------
# DATA COLLECTION
# -------------------
print("Starting data collection...")

data = {}  # experiment -> column -> timestep -> list of values

for exp_dir in experiment_dirs:
    exp_name = os.path.basename(exp_dir.rstrip("/"))
    data[exp_name] = {col: {} for col in plot_columns}

    for fname in sorted(os.listdir(exp_dir)):
        if not fname.endswith(".pkl"):
            continue

        filepath = os.path.join(exp_dir, fname)
        try:
            with open(filepath, "rb") as f:
                df = pickle.load(f)
        except Exception as e:
            print(f"[WARN] Failed to load {filepath}: {e}")
            continue

        # Parse timestep from filename
        try:
            timestep = int(fname.split("_")[-1].split(".")[0])
        except ValueError:
            print(f"[WARN] Could not parse timestep from {fname}, skipping")
            continue

        for col in plot_columns:
            if col not in df.columns:
                print(f"[INFO] Column '{col}' not found in {fname} (experiment {exp_name}), skipping for this file.")
                continue

            values = df[col].dropna().values
            if len(values) == 0:
                continue

            if timestep not in data[exp_name][col]:
                data[exp_name][col][timestep] = []

            data[exp_name][col][timestep].extend(values)

print("Data collection complete.")


# -------------------
# PLOTTING
# -------------------
print("Starting plotting...")

for col in plot_columns:
    is_bool = False
    for exp_name in data:
        # If any experiment has booleans, treat as boolean plot
        if any(isinstance(v, (bool, np.bool_)) for vs in data[exp_name][col].values() for v in vs):
            is_bool = True
            break

    plt.figure(figsize=(8, 6))

    for exp_name, exp_data in data.items():
        if col not in exp_data or len(exp_data[col]) == 0:
            print(f"[INFO] No data for column '{col}' in experiment {exp_name}, skipping.")
            continue

        timesteps = sorted(exp_data[col].keys())
        if is_bool:
            # % success per timestep
            means = []
            for t in timesteps:
                vals = exp_data[col][t]
                pct_true = np.mean(vals) * 100.0
                means.append(pct_true)

            plt.plot(timesteps, means, label=exp_name)

        else:
            # Numeric columns -> IQM plots
            iqm_vals = []
            ci_low, ci_high = [], []
            q25, q75 = [], []

            for t in timesteps:
                vals = np.array(exp_data[col][t], dtype=float)
                iqm_vals.append(interquartile_mean(vals))
                lo, hi = bootstrap_ci(vals)
                ci_low.append(lo)
                ci_high.append(hi)
                q25.append(np.percentile(vals, 25))
                q75.append(np.percentile(vals, 75))

            # Plot IQM + CI
            plt.plot(timesteps, iqm_vals, label=f"{exp_name} (IQM)")
            plt.fill_between(timesteps, ci_low, ci_high, alpha=0.2)

    plt.title(f"{col} over time")
    plt.xlabel("Timestep")
    ylabel = "Success % (True)" if is_bool else col
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Save figure
    suffix = "bool" if is_bool else "iqm_ci"
    out_path = os.path.join(output_dir, f"{col}_{suffix}.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")

    # For numeric: also make IQM + quartiles plot
    if not is_bool:
        plt.figure(figsize=(8, 6))
        for exp_name, exp_data in data.items():
            if col not in exp_data or len(exp_data[col]) == 0:
                continue

            timesteps = sorted(exp_data[col].keys())
            iqm_vals, q25, q75 = [], [], []

            for t in timesteps:
                vals = np.array(exp_data[col][t], dtype=float)
                iqm_vals.append(interquartile_mean(vals))
                q25.append(np.percentile(vals, 25))
                q75.append(np.percentile(vals, 75))

            plt.plot(timesteps, iqm_vals, label=f"{exp_name} (IQM)")
            plt.fill_between(timesteps, q25, q75, alpha=0.2)

        plt.title(f"{col} over time (Quartile bounds)")
        plt.xlabel("Timestep")
        plt.ylabel(col)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        out_path = os.path.join(output_dir, f"{col}_iqm_quartiles.png")
        plt.savefig(out_path)
        plt.close()
        print(f"Saved {out_path}")

print("All plots complete.")
