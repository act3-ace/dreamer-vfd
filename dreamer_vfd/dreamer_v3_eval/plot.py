import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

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
