import pandas as pd

# Function to flatten the tuple of dictionaries into separate columns
def separate_dict_columns(df, column_name):
    # Split the tuple of dictionaries into separate columns
    # First, expand the tuple into separate columns
    dicts = pd.DataFrame(df[column_name].tolist(), columns=[f"dict_{i}" for i in range(len(df[column_name][0]))])

    # Flatten each dictionary into individual columns, applying the suffix to the column names
    suffixes = ["cumulative", "final"]
    flattened_columns = pd.concat(
        [pd.json_normalize(dict_col).add_suffix(f"_{suffixes[i]}_{column_name}") for i, dict_col in enumerate(dicts.T.values)],
        axis=1
    )

    # Combine with the original DataFrame (excluding the original 'info' column)
    df = df.drop(columns=[column_name]).join(flattened_columns)

    return df

# Function to calculate and save statistics
def calculate_stats(df, df_name):
    stats = []  # List to hold the statistics for each column

    for column in df.columns:
        column_stats = {
            'Column': column,
            'DataFrame': df_name,
            'Type': None,
            'Mean': None,
            'Median': None,
            'Mode': None,
            '25th Percentile': None,
            '75th Percentile': None,
            'Percentage of True': None
        }

        if pd.api.types.is_bool_dtype(df[column]):
            true_percentage = (df[column].mean()) * 100
            column_stats['Type'] = 'Boolean'
            column_stats['Percentage of True'] = f"{true_percentage:.2f}%"

        elif pd.api.types.is_string_dtype(df[column]):
            column_stats['Type'] = 'String'
            # Add value counts for string columns as separate columns
            value_counts = df[column].value_counts(normalize=True) * 100
            for value, percentage in value_counts.items():
                column_stats[f'Value Count: {value}'] = f"{percentage:.2f}%"

        elif pd.api.types.is_numeric_dtype(df[column]):
            mean = df[column].mean()
            median = df[column].median()
            mode = df[column].mode()[0] if not df[column].mode().empty else None
            q25 = df[column].quantile(0.25)
            q75 = df[column].quantile(0.75)

            column_stats.update({
                'Type': 'Numeric',
                'Mean': mean,
                'Median': median,
                'Mode': mode,
                '25th Percentile': q25,
                '75th Percentile': q75
            })

        else:
            column_stats['Type'] = 'Unsupported'

        # Append stats to the list
        stats.append(column_stats)

    return stats


# ### Single eval data file parse

# # filename = "/data/petabyte/dreamer_vfd/mppi_tests/default/eval_data_final.pkl"
# # filename = "/home/john/AFRL/vfd/github/dreamer-vfd/logs/runs/dreamer_vfd/MOWeightedSixDofInspection-v0/baseline_6dof_h=0.2_fr=0.5_no-illum_pivot=200/10k_eval_data.pkl"
# # filename = "/home/john/AFRL/vfd/github/dreamer-vfd/logs/runs/dreamer_vfd/MOWeightedSixDofInspection-v0/baseline_6dof_h=0.2_fr=0.5_no-illum_pivot=200/20k_eval_data.pkl"
# # filename = "/home/john/AFRL/vfd/github/dreamer-vfd/logs/runs/dreamer_vfd/MOWeightedSixDofInspection-v0/baseline_6dof_h=0.2_fr=0.5_no-illum_pivot=200/30k_eval_data.pkl"
# # filename = "/home/john/AFRL/vfd/github/dreamer-vfd/logs/runs/dreamer_vfd/MOWeightedSixDofInspection-v0/baseline_6dof_h=0.2_fr=0.5_no-illum_pivot=200/40k_eval_data.pkl"
# # filename = "/home/john/AFRL/vfd/github/dreamer-vfd/logs/runs/dreamer_vfd/MOWeightedSixDofInspection-v0/baseline_6dof_h=0.2_fr=0.5_no-illum_pivot=200/200k_eval_data.pkl"
# filename = "/home/john/AFRL/vfd/github/dreamer-vfd/logs/runs/dreamer_vfd/MOWeightedSixDofInspection-v0/baseline_6dof_h=0.2_fr=0.5_no-illum_pivot=200/50k_eval_data.pkl"


# expr_name = "baseline_6dof_fr=0.5_h=0.2_pivot=200_50k"

# # Load the DataFrame from the pickle file
# df1 = pd.read_pickle(filename)

# # Parse PlanAccuracy columns
# df1 = separate_dict_columns(df1, "PlanAccuracy")

# # Collect statistics
# stats_df1 = calculate_stats(df1, expr_name)

# # Convert the stats into a DataFrame
# stats_df = pd.DataFrame(stats_df1)

# # Save the stats to a CSV file
# stats_df.to_csv(f'{expr_name}_stats.csv', index=False)



### Multiple eval data files parse

import os
import re

def find_files_with_suffix(directory_path, suffix):
    regex = re.compile(suffix)
    matching_files = []
    for filename in os.listdir(directory_path):
        if regex.search(filename):
            full_path = os.path.join(directory_path, filename)
            if os.path.isfile(full_path):
                matching_files.append(full_path)
    return matching_files


# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_cem"
# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection-3dof_dv3"
# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection-3dof_dvfd"
# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_cem"
# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_dv3"
# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_dvfd"

# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/3dof_inspection/inspection_cem"
# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/3dof_inspection/inspection-3dof_dv3"
# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/3dof_inspection/inspection-3dof_dvfd"
# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/docking/docking_cem"
# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/docking/docking_dv3"
# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/sc/docking/docking_dvfd"

# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_cem"
# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection-3dof_dv3"

# exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_mppi"
exp_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_mppi"


# final ckpt suffixes
suffixes = ["eval_data_\d+_500000.pkl"]


# sample complexity suffixes
# suffixes = ["_" + str(x) + ".pkl" for x in range(0, 510000, 50000)]
# suffixes[0] = "_10000.pkl"


for suffix in suffixes:
    filenames = find_files_with_suffix(exp_path, suffix)

    expr_name = "docking_mppi"

    dataframes = []

    for filename in filenames:

        ckpt_expr_name = f"{expr_name}__ckpt:{suffix}"

        # Load the DataFrame from the pickle file
        df1 = pd.read_pickle(filename)

        # Parse PlanAccuracy columns
        df1 = separate_dict_columns(df1, "Plan Accuracy")

        dataframes.append(df1)

    combined_df = pd.concat(dataframes, ignore_index=True)

    # Collect statistics
    stats_df1 = calculate_stats(combined_df, ckpt_expr_name)

    # Convert the stats into a DataFrame
    stats_df = pd.DataFrame(stats_df1)

    # Save the stats to a CSV file
    stats_df.to_csv(f'{ckpt_expr_name}_stats.csv', index=False)
