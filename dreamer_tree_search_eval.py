"""Module to run tree search/planning version of evaluation.
"""
import os
import re
import pathlib
import importlib
from typing import Tuple
from pathlib import Path
import yaml

import sheeprl
from sheeprl.cli import check_configs_evaluation
from sheeprl.utils.utils import dotdict
import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf, open_dict
from lightning import Fabric

from dreamer_vfd.utils.eval import best_checkpoint


def parse_ckpt_seed(ckpt_filename: str) -> Tuple[int, int]:
    """
    parse_ckpt_seed Extracts the checkpoint number and the seed of the given
    checkpoint file.

    This method assumes a certain file format and directory structure. It
    should be {exp-name}/{seed_X}/version_0/checkpoint/{ckpt_X_0.ckpt}

    Args:
        ckpt_filename (str): name of the full checkpoint path.

    Returns:
        Tuple[int, int]: the checkpoint number and seed number
    """
    # Extract seed number
    seed_match = re.search(r"seed_(\d+)", ckpt_filename)
    seed_number = int(seed_match.group(1)) if seed_match else None

    # Extract checkpoint number
    checkpoint_match = re.search(r"ckpt_(\d+)_\d+", ckpt_filename)
    checkpoint_number = int(checkpoint_match.group(1)) if checkpoint_match else None

    return checkpoint_number, seed_number


if __name__ == "__main__":
    # TODO: get values from cmd line args
    CONFIG_PATH = "dreamer_vfd/configs"
    CONFIG_NAME = "dreamer_vfd_tree_search_config"

    # get our dreamer_vfd dir where our configs dir is
    sheeprl_dir = pathlib.Path(sheeprl.__file__).parent.resolve()

    # add os env var so sheeprl will look in our configs dir as well
    os.environ["SHEEPRL_SEARCH_PATH"] = str(os.path.join(sheeprl_dir, "configs"))

    # define decorated evaluation function
    @hydra.main(version_base="1.13", config_path=CONFIG_PATH, config_name=CONFIG_NAME)
    def evaluation(cfg: DictConfig):
        """Copy of sheeprl's cli.py evaluation function v0.4.5.dev0.

        We modify evaluation to find multiples seeds per experiment and find all the checkpoints for
        the experiment. After this, it runs evaluation for some number of episodes for each seed and
        each checkpoint. The metrics are saved to a file in evaluation where it can be plotted later.

        Args:
            cfg (DictConfig): Hydra config found by decorator.
        """
        # get possible data options
        ckpt_file = cfg.checkpoint_path
        eval_data_path = cfg.exp_eval_file

        assert (
            ckpt_file != "none" or eval_data_path != "none"
        ), "checkpoint_path and exp_eval_file cannot both be 'none'."

        if ckpt_file == "none":
            # get ckpt file from eval data
            assert os.path.exists(eval_data_path), f"The experiment path {eval_data_path} doesn't exist."

            # load in eval data
            eval_dataframe = pd.read_pickle(eval_data_path)

            # make sure exp names resolve
            exp_name = cfg.experiment_name
            available_exp_names = eval_dataframe["Experiment"].unique()

            if len(available_exp_names) > 1:
                assert (
                    exp_name in available_exp_names
                ), f"Experiment '{exp_name}' is not in eval_dataframe. Available experiments are: {available_exp_names}"
                # make eval data only contain that experiment
                eval_dataframe = eval_dataframe[eval_dataframe["Experiment"] == exp_name]

            # find the best checkpoint in eval data
            metric_col = cfg.checkpoint_selection.metric
            method = cfg.checkpoint_selection.method
            agent_df, best_ckpt, best_seed = best_checkpoint(eval_dataframe, metric_col, method)
            print(f"Best checkpoint and seed for {method} average {metric_col} is {best_ckpt} and {best_seed}")
            ckpt_file = agent_df["Checkpoint Path"].unique()[0]
        else:
            # extract checkpoint and seed number
            best_ckpt, best_seed = parse_ckpt_seed(ckpt_file)
            # convert str to Path
            ckpt_file = Path(ckpt_file)

        # make sure ckpt exists
        # replace /opt/home with /data/petabyte
        ckpt_file = Path(ckpt_file.as_posix().replace("/opt/home", "/data/petabyte"))
        assert os.path.exists(ckpt_file), f"Checkpoint {ckpt_file}, does not exist."

        # Load the checkpoint configuration
        ckpt_cfg = OmegaConf.load(ckpt_file.parent.parent.parent / ".hydra" / "config.yaml")

        # configure and make output folder
        output_folder = cfg.get("output_folder", "./tree_search_eval")
        output_folder = os.path.join(
            output_folder,
            f"ckpt_{best_ckpt}_seed_{best_seed}",
            f"horizon_{cfg.planning_horizon}_nodes_{cfg.max_child_nodes}",
        )
        os.makedirs(output_folder, exist_ok=True)
        cfg.output_folder = output_folder

        with open_dict(cfg):
            cfg.checkpoint_path = ckpt_file
            capture_video = getattr(cfg.env, "capture_video", False)
            cfg.env = {"capture_video": capture_video, "num_envs": 1}
            cfg.exp = {}
            cfg.algo = {}
            cfg.fabric = {
                "devices": 1,
                "num_nodes": 1,
                "strategy": "auto",
                "accelerator": getattr(cfg.fabric, "accelerator", "auto"),
            }

            # Merge configs
            ckpt_cfg.merge_with(cfg)

            # Update values after merge
            run_name = Path(
                os.path.join(
                    os.path.basename(ckpt_file.parent.parent.parent),
                    os.path.basename(ckpt_file.parent.parent),
                    "evaluation",
                )
            )
            ckpt_cfg.run_name = str(run_name)
            ckpt_cfg.ckpt_num = int(best_ckpt)

        # Check the validity of the configuration and run the evaluation
        check_configs_evaluation(ckpt_cfg)

        ckpt_cfg = dotdict(OmegaConf.to_container(ckpt_cfg, resolve=True, throw_on_missing=True))

        # write final config to output folder
        with open(f"{output_folder}/config.yaml", "w") as file:  # pylint: disable=W1514
            yaml.dump(ckpt_cfg, file)

        # TODO: change the number of devices when FSDP will be supported
        accelerator = ckpt_cfg.fabric.get("accelerator", "auto")
        fabric: Fabric = hydra.utils.instantiate(
            ckpt_cfg.fabric,
            accelerator=accelerator,
            devices=1,
            num_nodes=1,
            _convert_="all",
        )
        # set the seed for the trial
        fabric.seed_everything(cfg.env_seed)

        # Load the checkpoint
        state = fabric.load(ckpt_cfg.checkpoint_path)

        task = importlib.import_module("dreamer_vfd.dreamer_v3_eval.evaluate")
        command = task.__dict__["evaluate"]
        baseline_df, ep_df, step_df = fabric.launch(command, ckpt_cfg, state, True)

        baseline_df.to_pickle(os.path.join(output_folder, "baseline_ep_data.pkl"))
        ep_df.to_pickle(os.path.join(output_folder, "episode_data.pkl"))
        step_df.to_pickle(os.path.join(output_folder, "step_data.pkl"))

    # Call high level evaluation function
    evaluation()  # pylint: disable=E1120
