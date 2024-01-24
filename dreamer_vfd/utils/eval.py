import os
from pathlib import Path
from typing import List, Tuple, Literal

from pandas import DataFrame


def get_seed_paths(exp_path: Path) -> List[Path]:
    """Gets all subdirectories that contain "seed", meaning if they are subdirectories
    of an experiment, they will be a separate run of the same configuration except for
    the seed.

    Args:
        exp_path (Path): High level experiment path.

    Returns:
        List[Path]: list of the paths to each experiment seed run
    """
    # init seed path list
    exp_seeds = []
    # get all exp sub directories that are separate runs (seeds)
    exp_subdirs = os.listdir(exp_path)
    for subdir in exp_subdirs:
        if "seed" in subdir:
            exp_seeds.append(Path(os.path.join(exp_path, subdir)))
    return exp_seeds


def get_checkpoint_data(seed_paths: List[str]) -> List[Tuple[int, int, Path, bool]]:
    """For each seed directory, find all checkpoint files and their paths in the
    version_0/checkpoint directory. Returns a list containing relevant checkpoint
    data sorted by seed number and checkpoint number.

    Args:
        seed_paths (List[str]): Paths to each seed run of an experiment.

    Returns:
        List[Tuple[int, int, Path, bool]]: list of tuples with seed number, ckpt number, ckpt
        path, and bool for final checkpoint or not.
    """
    # init checkpoint path list
    ckpt_list = []
    # for each seed path, get and add list of checkpoint paths
    for seed_dir in seed_paths:
        seed_ckpt_list = []  # just add to this so we can sort later
        ckpt_dir = os.path.join(seed_dir, "version_0", "checkpoint")
        ckpt_subdirs = os.listdir(ckpt_dir)
        num_ckpts = 0
        # for each potential ckpt dir, make sure it is a checkpoint
        # if it is, add it to seed_ckpt_list
        for ckpt_subdir in ckpt_subdirs:
            if ".ckpt" in ckpt_subdir:
                num_ckpts += 1
                seed_ckpt_list.append(
                    (
                        int(seed_dir.name.replace("seed_", "")),
                        int(ckpt_subdir.split("_")[1]),
                        Path(os.path.join(ckpt_dir, ckpt_subdir)),
                        False,
                    )
                )
        print(f"Found {num_ckpts} checkpoints in {ckpt_dir}.")
        # sort checkpoints
        seed_ckpt_list = sorted(seed_ckpt_list)
        # set last checkpoint bool value to True
        seed_ckpt_list[-1] = (seed_ckpt_list[-1][0], seed_ckpt_list[-1][1], seed_ckpt_list[-1][2], True)
        # add sorted seed ckpt list to total ckpt list
        ckpt_list.extend(seed_ckpt_list)
    return ckpt_list


def best_checkpoint(eval_df: DataFrame, metric_col: str, method: Literal["max", "min"]) -> Tuple[DataFrame, int, int]:
    """
    best_checkpoint Finds the best agent checkpoint and seed by the metric_col using the method.

    Args:
        eval_df (DataFrame): data
        metric_col (str): which column is used for finding the best agent
        method (Literal[&quot;max&quot;, &quot;min&quot;]): method to use for the statistics. "max" or "min"

    Returns:
        Tuple[DataFrame, int, int]: data for the single checkpoint and seed of the best agent,
            the best checkpoint, the best seed
    """
    # get the row of the mean of the best metric to determine best agent by, use y_axis by default
    if method == "max":
        best_metric_ckpt, best_metric_seed = eval_df.groupby(["Checkpoint", "Seed"])[metric_col].mean().idxmax()
    elif method == "min":
        best_metric_ckpt, best_metric_seed = eval_df.groupby(["Checkpoint", "Seed"])[metric_col].mean().idxmin()
    else:
        print(f"Method {method} is not valid. Using max method.")
        best_metric_ckpt, best_metric_seed = eval_df.groupby(["Checkpoint", "Seed"])[metric_col].mean().idxmax()
    return (
        eval_df.loc[(eval_df["Checkpoint"] == best_metric_ckpt) & (eval_df["Seed"] == best_metric_seed)],
        best_metric_ckpt,
        best_metric_seed,
    )
