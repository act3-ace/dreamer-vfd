import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# --- Utility functions ---
def interquartile_mean(data):
    """Compute interquartile mean, ignoring NaNs."""
    data = np.asarray(data)
    data = data[~np.isnan(data)]
    if len(data) == 0:
        return np.nan
    q25, q75 = np.percentile(data, [25, 75])
    mask = (data >= q25) & (data <= q75)
    return data[mask].mean()

def mean_ci(data, confidence=0.95):
    """Compute mean and CI for numeric or boolean data."""
    data = np.asarray(data)
    data = data[~pd.isna(data)]
    if len(data) == 0:
        return np.nan, (np.nan, np.nan)

    # Boolean → treat as Bernoulli
    if data.dtype == bool or set(np.unique(data)).issubset({0, 1}):
        p = np.mean(data.astype(float))
        n = len(data)
        if n == 0:
            return np.nan, (np.nan, np.nan)
        # Wilson score interval
        z = stats.norm.ppf(0.5 + confidence / 2.0)
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        halfwidth = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
        return p, (center - halfwidth, center + halfwidth)

    # Numeric
    mean = np.mean(data)
    sem = stats.sem(data)
    h = sem * stats.t.ppf((1 + confidence) / 2., len(data) - 1) if len(data) > 1 else 0
    return mean, (mean - h, mean + h)

# --- Main plotting function ---
def plot_experiments(experiment_dirs, columns_to_plot, output_dir="plots"):
    os.makedirs(output_dir, exist_ok=True)

    raw_data = {}

    # Load all data once
    experiment_data = {}
    for exp_dir in experiment_dirs:
        exp_name = os.path.basename(exp_dir)
        all_data = []
        for file in os.listdir(exp_dir):
            if file.endswith(".pkl"):
                try:
                    with open(os.path.join(exp_dir, file), "rb") as f:
                        df = pickle.load(f)
                    if isinstance(df, pd.DataFrame):
                        all_data.append(df)
                except Exception as e:
                    print(f"Failed to load {file} in {exp_name}: {e}")
        if all_data:
            experiment_data[exp_name] = pd.concat(all_data, ignore_index=True)

    # Aggregate and plot
    for col in columns_to_plot:
        plt.figure(figsize=(8, 6))
        for exp_name, df in experiment_data.items():
            if col not in df.columns:
                print(f"Column '{col}' not found in {exp_name}, skipping.")
                continue

            grouped = df.groupby("Checkpoint")[col].apply(list)

            # Mean + 95% CI
            means, lowers, uppers = [], [], []
            for _, values in grouped.items():
                mean, (lo, hi) = mean_ci(values)
                means.append(mean)
                lowers.append(lo)
                uppers.append(hi)
            timesteps = grouped.index

            plt.plot(timesteps, means, label=f"{exp_name} (Mean)")
            if col != "Success":
                plt.fill_between(timesteps, lowers, uppers, alpha=0.3)

            raw_data[f"{col}-{exp_name}-mean"] = {
                "timesteps": timesteps,
                "means": means,
                "uppers": uppers,
                "lowers": lowers
            }

        if col != "Success":
            plt.title(f"{col} (Mean ± 95% CI)")
        else:
            plt.title(f"{col} (%)")
        plt.xlabel("Timestep")
        plt.ylabel(col)
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f"{col}_mean_ci.png"))
        plt.close()

        # --- Second plot: IQM with IQR band (skip if boolean) ---
        is_boolean = df[col].dropna().map(lambda x: x in [0,1,True,False]).all()
        if is_boolean:
            print(f"Skipping IQM/IQR plot for boolean column '{col}'.")
            continue

        plt.figure(figsize=(8, 6))
        for exp_name, df in experiment_data.items():
            if col not in df.columns:
                continue

            grouped = df.groupby("Checkpoint")[col].apply(list)

            iqms, p25s, p75s = [], [], []
            for _, values in grouped.items():
                iqms.append(interquartile_mean(values))
                p25s.append(np.nanpercentile(values, 25))
                p75s.append(np.nanpercentile(values, 75))
            timesteps = grouped.index

            plt.plot(timesteps, iqms, label=f"{exp_name} (IQM)")
            plt.fill_between(timesteps, p25s, p75s, alpha=0.3)

            raw_data[f"{col}-{exp_name}-iqm"] = {
                "timesteps": timesteps,
                "iqms": iqms,
                "p25s": p25s,
                "p75s": p75s
            }

        plt.title(f"{col} (IQM ± IQR)")
        plt.xlabel("Timestep")
        plt.ylabel(col)
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f"{col}_iqm_iqr.png"))
        plt.close()

        # save data
        filename = "raw_data.pkl"
        pickle.dump(raw_data, open(filename, 'wb'))


# -------------------
# CONFIG
# -------------------
experiment_dirs = [
        # "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/docking/docking_cem",
        # "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/docking/docking_dv3",
        # "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/docking/docking_dvfd",
        # "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/docking/docking_mppi",

        "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/3dof_inspection/inspection_cem",
        "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/3dof_inspection/inspection-3dof_dv3",
        "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/3dof_inspection/inspection-3dof_dvfd",
        "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/3dof_inspection/inspection_mppi",
]

plot_columns = [
    # # docking
    # "Scalar Reward",
    # "DeltaV",
    # "Success",
    # "Component Rewards.distance_pivot_reward",
    # "Component Rewards.docking_success_reward",
    # # "Component Rewards.velocity_constraint",
    # "Component Rewards.timeout_reward",
    # # "Component Rewards.timeout",
    # # "Component Rewards.out_of_bounds",
    # "Component Rewards.out_of_bounds_reward",
    # "Component Rewards.velocity_constraint_reward",
    # # "Component Rewards.delta_v",
    # # "Component Rewards.crash",
    # "Component Rewards.crash_reward",
    # # "Component Rewards.distance_pivot",
    # "Component Rewards.delta_v_reward",
    # # "Component Rewards.success",

    # inspection
    "Scalar Reward",
    "DeltaV",
    "Success",
    "Inspected Points",
    "Component Rewards.points_reward",
    "Component Rewards.deltav_reward",
    "Component Rewards.success_reward",
    "Component Rewards.crash_reward",
    "Component Rewards.max_dist_reward",

]  # only these will be processed


plot_experiments(experiment_dirs, plot_columns)
