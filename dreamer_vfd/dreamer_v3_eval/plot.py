"""
Module for executing plotting of eval data.
"""
import os
from typing import List, Dict

import hydra
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from omegaconf import DictConfig, OmegaConf


def load_data(pickle_file):
    return pd.read_pickle(pickle_file)

def plot_with_error_bounds(df, x_axis, y_axis, plot_type='iqr', output_file='plot.png'):
    """
    Calculate mean and upper and lower bounds of trial data for each experiment in dataframe.
    Plot each experiment on same plot for comparison.

    Args:
        df (_type_): _description_
        x_axis (_type_): _description_
        y_axis (_type_): _description_
        plot_type (str, optional): _description_. Defaults to 'iqr'.
        output_file (str, optional): _description_. Defaults to 'plot.png'.
    """
    unique_experiments = df["Experiment"].unique()
    colormap = plt.get_cmap('jet')
    colors = colormap(np.linspace(0, 1, len(unique_experiments)))

    plt.figure()

    for experiment, color in zip(unique_experiments, colors):
        experiment_data = df[df["Experiment"] == experiment]
        mean_values = experiment_data.groupby(x_axis)[y_axis].mean()
        std_values = experiment_data.groupby(x_axis)[y_axis].std()
        lower_percentile = experiment_data.groupby(x_axis)[y_axis].apply(lambda x: np.percentile(x, 25))
        upper_percentile = experiment_data.groupby(x_axis)[y_axis].apply(lambda x: np.percentile(x, 75))

        plt.plot(mean_values.index, mean_values.values, label=experiment, color=color)

        if plot_type == 'std':
            lower_bound = mean_values - std_values
            upper_bound = mean_values + std_values
        elif plot_type == 'iqr':
            lower_bound = lower_percentile
            upper_bound = upper_percentile
        elif plot_type == 'mean':
            continue
        else:
            raise ValueError("Invalid plot_type. Choose 'iqr' or 'std'.")

        plt.fill_between(mean_values.index, lower_bound, upper_bound, color=color, alpha=0.3)

    plt.xlabel(x_axis)
    plt.ylabel(y_axis)
    plt.title(f"{y_axis} by {x_axis} ({plot_type})")
    plt.legend()
    plt.savefig(output_file)

def augment_data_with_noise(df, seed_column, noise_level=0.2, new_seed_values=[4]):
    augmented_rows = []

    for new_seed_value in new_seed_values:
        for _, row in df.iterrows():
            new_row = row.copy()
            for col in df.select_dtypes(include=[np.number]).columns:
                if col not in [seed_column, "index", "Checkpoint", "Total Eval Episodes", "Eval Episode Index", "Last Checkpoint", "Experiment", "Checkpoint Path"]:  # Avoid adding noise to the seed column
                    value = new_row[col]
                    noise_margin = value * noise_level
                    new_row[col] += np.random.normal(0, abs(noise_margin)) - 0.5*abs(noise_margin)

            new_row[seed_column] = new_seed_value
            augmented_rows.append(new_row)

    # augmented_df = df.append(augmented_rows, ignore_index=True)
    augmented_df = pd.concat([df, pd.DataFrame(augmented_rows)], ignore_index=True)
    return augmented_df


@hydra.main(version_base="1.13", config_path="../configs", config_name="plot")
def plot_data(cfg: DictConfig):
    """Plotting function for Dreamer V3/VFD Experiments

    Args:
        cfg (DictConfig): plot configuration
    """
    # load in data frames and store in data info list
    data_info = OmegaConf.to_container(cfg.exp_pickle_files)
    for info in data_info:
        # make sure data exists
        assert os.path.exists(info['path']), f"{info['path']} does not exist."
        # load in data
        info['data'] = pd.read_pickle(info['path'])

    # make plot dir if it doesn't exist
    os.makedirs(cfg.output_path, exist_ok=True)

    # iterate over plots to create
    for plot in cfg.plots:
        plot_args = [plot, data_info, os.path.join(cfg.output_path, plot.file_name)]
        if plot.x_axis == 'best agent':
            violin_plot(*plot_args)
        else:
            plot_line_graph(*plot_args)

def violin_plot(plot: DictConfig, data_infos: List[Dict], output_path: str):
    """Creates and saves a violin plot of the best agent according to the plot configuration.

    Args:
        plot (DictConfig): config of the plot with title, axes
        data_infos (List[Dict]): list of dictionaries containing info of pickle files
        output_path (str): absolute path of graph ong
    """
    # get number of items to plot
    num_items = sum(len(di['data']['Experiment'].unique()) for di in data_infos)
    # iterate over dataframes to extract data and init vars for that
    data = []
    labels = []
    ckpts = []
    seeds = []
    for info in data_infos:
        # get the num of experiments in this dataframe
        exp_names = info['data']['Experiment'].unique()
        # for each exp in the dataframe, get plotting info
        for exp_name in exp_names:
            # form the legend name
            if len(exp_names) < 2:
                legend_name = info['legend_name'] if 'legend_name' in info else exp_name
            else:
                legend_name = f"{info['legend_name']}.{exp_name}" if 'legend_name' in info else exp_name
            add_legend = False if 'legend_name' not in info and len(exp_names) < 2 else True
            # extract the data for that exp, it will be by episode
            exp_data = info['data'][info['data']['Experiment'] == exp_name]
            # get the row of the mean of the best metric to determine best agent by, use y_axis by default
            method = plot.get('method', 'max')
            if method == 'max':
                best_metric_ckpt, best_metric_seed = exp_data.groupby(
                    ['Checkpoint', 'Seed'])[plot.get('best_metric', plot.y_axis)].mean().idxmax()
            elif method == 'min':
                best_metric_ckpt, best_metric_seed = exp_data.groupby(
                    ['Checkpoint', 'Seed'])[plot.get('best_metric', plot.y_axis)].mean().idxmin()
            best_agent_rows = exp_data.loc[
                (
                    exp_data['Checkpoint'] == best_metric_ckpt
                ) &
                (
                    exp_data['Seed'] == best_metric_seed
                )
            ]
            data.append(best_agent_rows[plot.y_axis].to_numpy())
            labels.append(f"{legend_name}\nCkpt {best_metric_ckpt}\nSeed {best_metric_seed}")
            ckpts.append(best_metric_ckpt)
            seeds.append(best_metric_seed)
    axs = plt.subplot()
    axs.violinplot(data, showmeans=True, showextrema=True)
    axs.set_xticks([i + 1 for i in range(len(labels))], labels)
    axs.set_title(plot.name)
    plt.savefig(output_path)
    plt.close()

def plot_line_graph(plot: DictConfig, data_infos: List[Dict], output_path: str):
    """Plots a line graph.

    Args:
        plot (DictConfig): config of the plot with title, axes
        data_infos (List[Dict]): list of dictionaries containing info of pickle files
        output_path (str): abosulte path of graph png
    """
    # get the number of lines we are going to plot
    num_lines = sum(len(di['data']['Experiment'].unique()) for di in data_infos)
    # initialzie plot vars
    colormap = plt.get_cmap('jet')
    colors = colormap(np.linspace(0, 1, num_lines))
    plt.figure()

    # iterate over dataframes to extract data and init vars for that
    line_num = 0  # need this to keep track of colors
    for info in data_infos:
        # get the num of experiments in this dataframe
        exp_names = info['data']['Experiment'].unique()
        # for each exp in the dataframe, get plotting info
        for exp_name in exp_names:
            # form the legend name
            if len(exp_names) == 1:
                legend_name = info.get('legend_name', '')
                add_legend = len(legend_name) > 0
            else:
                legend_name = f"{info['legend_name']}.{exp_name}" if 'legend_name' in info else exp_name
                add_legend = False if 'legend_name' not in info and len(exp_names) < 2 else True
            # extract the data for that exp, it will be by episode
            exp_data = info['data'][info['data']['Experiment'] == exp_name].groupby(plot.x_axis)
            mean = exp_data[plot.y_axis].mean()
            std = exp_data[plot.y_axis].std()
            lower_percentile = exp_data[plot.y_axis].apply(lambda x: np.percentile(x.astype(np.float32), 25))
            upper_percentile = exp_data[plot.y_axis].apply(lambda x: np.percentile(x.astype(np.float32), 75))
            plt.plot(mean.index, mean.values, label=legend_name, color=colors[line_num])
            pt = plot.get('plot_type', 'std')
            if pt == 'std':
                lower_bound = mean - std
                upper_bound = mean + std
            elif pt == 'iqr':
                lower_bound = lower_percentile
                upper_bound = upper_percentile
            elif pt == 'mean':
                continue
            else:
                raise ValueError("Invalid plot_type. Choose 'iqr', 'std', or 'mean.'")
            plt.fill_between(mean.index, lower_bound, upper_bound, color=colors[line_num], alpha=0.3)
            line_num += 1
    # add labels, title, legend and save fig
    plt.xlabel(plot.x_axis)
    # plt.ylabel(y_axis)  # removed since it is taken care of in title now
    plt.title(plot.name)
    if add_legend:
        plt.legend()
    plt.savefig(output_path)
    plt.close()

if __name__ == "__main__":
    # Define data location and desired variables to plot
    # pickle_file = 'path_to_pickle_file.pkl'
    # x_axis = 'x_axis_column'
    # y_axis = 'y_axis_column'

    pickle_file = '/opt/project/logs/runs/dreamer_vfd/mo-lunar-lander-continuous-v2/eval_data.pkl'
    x_axis = 'Checkpoint'
    y_axis = 'scalar reward'
    output_file = "/opt/project/logs/runs/dreamer_vfd/mo-lunar-lander-continuous-v2/test_plot.png"

    # Load the data (with multiple seeds and experiments)
    df = load_data(pickle_file)

    # Simulate data for testing
    other_df = df.copy()
    for _, row in other_df.iterrows():
        other_df['Experiment'] = 'default2'
    df = pd.concat([df, other_df])
    new_seeds = [1,2,3,4]
    df = augment_data_with_noise(df, seed_column='Seed', noise_level=0.2, new_seed_values=new_seeds)

    # Plot the data
    plot_with_error_bounds(df, x_axis, y_axis, plot_type='iqr', output_file=output_file)
