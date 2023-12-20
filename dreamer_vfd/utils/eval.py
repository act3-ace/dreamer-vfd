import os
from typing import List, Tuple
from pathlib import Path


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
        if 'seed' in subdir:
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
        ckpt_dir = os.path.join(seed_dir, 'version_0', 'checkpoint')
        ckpt_subdirs = os.listdir(ckpt_dir)
        num_ckpts = 0
        # for each potential ckpt dir, make sure it is a checkpoint
        # if it is, add it to seed_ckpt_list
        for ckpt_subdir in ckpt_subdirs:
            if '.ckpt' in ckpt_subdir:
                num_ckpts += 1
                seed_ckpt_list.append((
                    int(seed_dir.name.replace("seed_", "")),
                    int(ckpt_subdir.split("_")[1]),
                    Path(os.path.join(ckpt_dir, ckpt_subdir)),
                    False
                ))
        print(f"Found {num_ckpts} checkpoints in {ckpt_dir}.")
        # sort checkpoints
        seed_ckpt_list = sorted(seed_ckpt_list)
        # set last checkpoint bool value to True
        seed_ckpt_list[-1] = (seed_ckpt_list[-1][0], seed_ckpt_list[-1][1], seed_ckpt_list[-1][2], True)
        # add sorted seed ckpt list to total ckpt list
        ckpt_list.extend(seed_ckpt_list)
    return ckpt_list
