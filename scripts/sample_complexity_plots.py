import os
import re
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from tqdm import tqdm

def compute_interquartile_mean(data):
    """Compute the interquartile mean of a 1D numpy array."""
    q1, q3 = np.percentile(data, [25, 75])
    iq_data = data[(data >= q1) & (data <= q3)]
    return np.mean(iq_data)

def compute_confidence_interval(data, confidence=0.95):
    """Compute the confidence interval of the mean of data."""
    if len(data) == 0:
        return (np.nan, np.nan)
    mean = np.mean(data)
    sem = stats.sem(data)
    h = sem * stats.t.ppf((1 + confidence) / 2., len(data)-1)
    return mean - h, mean + h

def process_experiment(experiment_dir):
    """
    Loads all dataframes in the experiment directory, aggregates by
    seed_number and timesteps, and collects data to plot.
    """
    file_pattern = re.compile(r'eval_data_(\d+)_(\d+)\.pkl')
    aggregated_data = {}

    files = [f for f in os.listdir(experiment_dir) if f.endswith('.pkl')]
    for filename in tqdm(files, desc=f"Loading data from {experiment_dir}"):
        match = file_pattern.match(filename)
        if not match:
            continue
        seed_number = int(match.group(1))
        timestep = int(match.group(2))

        file_path = os.path.join(experiment_dir, filename)
        with open(file_path, 'rb') as f:
            df = pickle.load(f)

        # Filter to numeric columns only
        numeric_df = df.select_dtypes(include=[np.number])

        for metric in numeric_df.columns:
            if metric not in aggregated_data:
                aggregated_data[metric] = {}
            if seed_number not in aggregated_data[metric]:
                aggregated_data[metric][seed_number] = {}
            # Each timestep holds data: list of values (from different trials)
            aggregated_data[metric][seed_number][timestep] = numeric_df[metric].values


    return aggregated_data

def plot_metric(metric_name, data_by_experiment, experiment_labels, save_dir):
    """
    data_by_experiment: list of aggregated_data[metric_name] for each experiment
    experiment_labels: labels for legend
    """
    plt.figure(figsize=(12, 6))

    # Plot each experiment separately
    for exp_idx, seed_data in enumerate(data_by_experiment):
        all_timesteps = sorted({t for seed in seed_data.values() for t in seed})
        iqm_by_seed = {}
        ci_bounds = {}
        percentile_bounds = {}

        for seed, timestep_data in seed_data.items():
            iqms, lowers, uppers = [], [], []
            p25s, p75s = [], []
            for t in all_timesteps:
                data_points = timestep_data.get(t, np.array([]))
                if len(data_points) == 0:
                    iqms.append(np.nan)
                    lowers.append(np.nan)
                    uppers.append(np.nan)
                    p25s.append(np.nan)
                    p75s.append(np.nan)
                    continue

                iqm = compute_interquartile_mean(data_points)
                low_ci, high_ci = compute_confidence_interval(data_points)
                p25, p75 = np.percentile(data_points, [25, 75])

                iqms.append(iqm)
                lowers.append(low_ci)
                uppers.append(high_ci)
                p25s.append(p25)
                p75s.append(p75)

            iqm_by_seed[seed] = iqms
            ci_bounds[seed] = (lowers, uppers)
            percentile_bounds[seed] = (p25s, p75s)

        # Plot IQM with 95% CI for each seed
        for seed in iqm_by_seed:
            timesteps = all_timesteps
            iqms = iqm_by_seed[seed]
            lowers, uppers = ci_bounds[seed]
            plt.fill_between(timesteps, lowers, uppers, color='lightblue', alpha=0.2)
            plt.plot(timesteps, iqms, label=f"{experiment_labels[exp_idx]} - Seed {seed} (CI)")

    plt.title(f"{metric_name} - IQM with 95% CI")
    plt.xlabel("Timesteps")
    plt.ylabel(metric_name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{metric_name}_iqm_ci.png"))
    plt.close()

    # Plot IQM with 25th-75th percentile bounds
    plt.figure(figsize=(12, 6))
    for exp_idx, seed_data in enumerate(data_by_experiment):
        all_timesteps = sorted({t for seed in seed_data.values() for t in seed})
        iqm_by_seed = {}
        percentile_bounds = {}

        for seed, timestep_data in seed_data.items():
            iqms, p25s, p75s = [], [], []
            for t in all_timesteps:
                data_points = timestep_data.get(t, np.array([]))
                if len(data_points) == 0:
                    iqms.append(np.nan)
                    p25s.append(np.nan)
                    p75s.append(np.nan)
                    continue

                iqm = compute_interquartile_mean(data_points)
                p25, p75 = np.percentile(data_points, [25, 75])

                iqms.append(iqm)
                p25s.append(p25)
                p75s.append(p75)

            iqm_by_seed[seed] = iqms
            percentile_bounds[seed] = (p25s, p75s)

        for seed in iqm_by_seed:
            timesteps = all_timesteps
            iqms = iqm_by_seed[seed]
            p25s, p75s = percentile_bounds[seed]
            plt.fill_between(timesteps, p25s, p75s, color='lightgreen', alpha=0.2)
            plt.plot(timesteps, iqms, label=f"{experiment_labels[exp_idx]} - Seed {seed} (Percentiles)")

    plt.title(f"{metric_name} - IQM with 25th-75th Percentiles")
    plt.xlabel("Timesteps")
    plt.ylabel(metric_name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{metric_name}_iqm_percentiles.png"))
    plt.close()

def main(experiment_dirs):
    """
    experiment_dirs: list of paths to experiment directories.
    """
    experiment_labels = [os.path.basename(os.path.normpath(d)) for d in experiment_dirs]
    save_dir = "plots"
    os.makedirs(save_dir, exist_ok=True)

    # Load data for each experiment
    aggregated_by_experiment = []
    for d in experiment_dirs:
        aggregated_data = process_experiment(d)
        aggregated_by_experiment.append(aggregated_data)

    # Find all metrics (union over all experiments)
    all_metrics = set()
    for data in aggregated_by_experiment:
        all_metrics.update(data.keys())

    # Plot each metric
    for metric in all_metrics:
        data_by_experiment = [exp_data.get(metric, {}) for exp_data in aggregated_by_experiment]
        plot_metric(metric, data_by_experiment, experiment_labels, save_dir)

if __name__ == "__main__":
    # Replace with your experiment folder paths
    experiment_dirs = [
        "/home/john/AFRL/misc_files/test_eval_data",
        "/home/john/AFRL/misc_files/test_eval_data2",
        # "/home/john/AFRL/misc_files/test_eval_data_tiny",
    ]
    main(experiment_dirs)
