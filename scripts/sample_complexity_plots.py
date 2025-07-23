import os
import re
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from tqdm import tqdm


# METRIC_SURNAMES = {
#     "success": "Success",
#     "scalar reward": "Scalar Reward",
#     "InspectedPoints": "Inspected Points",
#     "DeltaV" : "Delta V",
# }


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

        numeric_df = df.select_dtypes(include=[np.number])
        bool_df = df.select_dtypes(include=['bool'])

        # Numeric metrics
        for metric in numeric_df.columns:
            if metric not in aggregated_data:
                aggregated_data[metric] = {}
            if seed_number not in aggregated_data[metric]:
                aggregated_data[metric][seed_number] = {}
            aggregated_data[metric][seed_number][timestep] = numeric_df[metric].values

        # Boolean metrics
        for metric in bool_df.columns:
            bool_metric_name = f"{metric}__bool"  # add suffix so we can identify later
            if bool_metric_name not in aggregated_data:
                aggregated_data[bool_metric_name] = {}
            if seed_number not in aggregated_data[bool_metric_name]:
                aggregated_data[bool_metric_name][seed_number] = {}
            aggregated_data[bool_metric_name][seed_number][timestep] = bool_df[metric].values

    return aggregated_data


def plot_metric(metric_name, data_by_experiment, experiment_labels, save_dir):
    """
    Plot one line per experiment: IQM over timesteps.
    Shade with 95% CI or percentiles.
    """
    # --- Plot IQM + 95% CI ---
    plt.figure(figsize=(12, 6))
    for exp_idx, seed_data in enumerate(data_by_experiment):
        # Find all timesteps across all seeds
        all_timesteps = sorted({t for s in seed_data.values() for t in s})
        iqms, lower_cis, upper_cis = [], [], []

        for t in all_timesteps:
            # Gather data points across all seeds at timestep t
            data_points = []
            for timestep_data in seed_data.values():
                if t in timestep_data:
                    data_points.extend(timestep_data[t])
            data_points = np.array(data_points)
            if len(data_points) == 0:
                iqms.append(np.nan)
                lower_cis.append(np.nan)
                upper_cis.append(np.nan)
                continue

            iqm = compute_interquartile_mean(data_points)
            low_ci, high_ci = compute_confidence_interval(data_points)
            iqms.append(iqm)
            lower_cis.append(low_ci)
            upper_cis.append(high_ci)

        plt.plot(all_timesteps, iqms, label=f"{experiment_labels[exp_idx]}")
        plt.fill_between(all_timesteps, lower_cis, upper_cis, alpha=0.2)

    plt.title(f"{metric_name} IQM")
    plt.xlabel("Timesteps")
    plt.ylabel(metric_name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{metric_name}_iqm_ci.png"))
    plt.close()

    # --- Plot IQM + percentiles ---
    plt.figure(figsize=(12, 6))
    for exp_idx, seed_data in enumerate(data_by_experiment):
        all_timesteps = sorted({t for s in seed_data.values() for t in s})
        iqms, p25s, p75s = [], [], []

        for t in all_timesteps:
            data_points = []
            for timestep_data in seed_data.values():
                if t in timestep_data:
                    data_points.extend(timestep_data[t])
            data_points = np.array(data_points)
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

        plt.plot(all_timesteps, iqms, label=f"{experiment_labels[exp_idx]}")
        plt.fill_between(all_timesteps, p25s, p75s, alpha=0.2)

    plt.title(f"{metric_name} IQM")
    plt.xlabel("Timesteps")
    plt.ylabel(metric_name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{metric_name}_iqm_percentiles.png"))
    plt.close()


def plot_boolean_metric(metric_name, data_by_experiment, experiment_labels, save_dir):
    """
    Plot one line per experiment: % of successful trials.
    """
    plt.figure(figsize=(12, 6))
    for exp_idx, seed_data in enumerate(data_by_experiment):
        all_timesteps = sorted({t for s in seed_data.values() for t in s})
        percentages = []

        for t in all_timesteps:
            data_points = []
            for timestep_data in seed_data.values():
                if t in timestep_data:
                    data_points.extend(timestep_data[t])
            data_points = np.array(data_points)
            if len(data_points) == 0:
                percentages.append(np.nan)
                continue

            percentage_true = np.mean(data_points) * 100
            percentages.append(percentage_true)

        plt.plot(all_timesteps, percentages, label=f"{experiment_labels[exp_idx]}")

    # plt.title(f"{metric_name.replace('__bool','')} - % Successful Trials")
    plt.title(f"Successful Episodes")
    plt.xlabel("Timesteps")
    plt.ylabel("Success Percentage (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{metric_name}_success_percentage.png"))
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

    for metric in all_metrics:
        data_by_experiment = [exp_data.get(metric, {}) for exp_data in aggregated_by_experiment]

        if metric.endswith('__bool'):
            # Boolean metric: plot as success percentage
            plot_boolean_metric(metric, data_by_experiment, experiment_labels, save_dir)
        else:
            # Numeric metric: plot IQM etc.
            plot_metric(metric, data_by_experiment, experiment_labels, save_dir)


if __name__ == "__main__":
    # Replace with your experiment folder paths
    experiment_dirs = [
        "/home/john/AFRL/misc_files/test_eval_data",
        "/home/john/AFRL/misc_files/test_eval_data2",
        # "/home/john/AFRL/misc_files/test_eval_data_tiny",
    ]
    main(experiment_dirs)
