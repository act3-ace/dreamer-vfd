import os
import pathlib
from pathlib import Path
import importlib
from datetime import datetime
import sheeprl  # pylint: disable=W0406

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf, open_dict

from sheeprl.cli import check_configs_evaluation
from sheeprl.utils.utils import dotdict
from lightning import Fabric

from dreamer_vfd.utils.eval import get_seed_paths, get_checkpoint_data

# import argparse


# def parse_args():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--config_name', help='Name of the eval config for the experiment', default='custom_eval_config')
#     parser.add_argument('--config_path', help='Path of the parent directory the eval config file is located', default='dreamer_vfd/configs')
#     config_args = parser.parse_args()
#     return config_args

if __name__ == "__main__":
    # # read config path and name from command line
    # args = parse_args()
    # config_path = args.config_path
    # config_name = args.config_name

    # TODO: get values from cmd line args
    config_path = "dreamer_vfd/configs"
    # config_name = "dreamer_vfd_eval_config"
    # config_name = "dreamer_v3_inspection_eval_config2"
    # config_name = "dreamer_vfd_inspection_eval_config"
    config_name = "dreamer_vfd_docking_eval_config"

    # get our dreamer_vfd dir where our configs dir is
    sheeprl_dir = pathlib.Path(sheeprl.__file__).parent.resolve()

    # add os env var so sheeprl will look in our configs dir as well
    os.environ["SHEEPRL_SEARCH_PATH"] = str(os.path.join(sheeprl_dir, "configs"))

    # define decorated evaluation function
    @hydra.main(version_base="1.13", config_path=config_path, config_name=config_name)
    def evaluation(cfg: DictConfig):
        """Copy of sheeprl's cli.py evaluation function v0.4.5.dev0.

        We modify evaluation to find multiples seeds per experiment and find all the checkpoints for
        the experiment. After this, it runs evaluation for some number of episodes for each seed and
        each checkpoint. The metrics are saved to a file in evaluation where it can be plotted later.

        Args:
            cfg (DictConfig): Hydra config found by decorator.
        """
        # set timestamp
        timestamp = datetime.now().strftime("%m%d%y-%H%M%S")
        exp_path = Path(cfg.experiment_path)
        assert os.path.exists(
            exp_path
        ), f"The experiment path {exp_path} doesn't exist."
        print(f"Finding seeds for experiment: {exp_path.name}")
        seed_paths = get_seed_paths(exp_path)
        print(
            f"Found seeds: {[seed_path.name for seed_path in seed_paths]}\nFinding checkpoints."
        )
        ckpt_data = get_checkpoint_data(seed_paths)
        dataframes = []
        step_dataframes = []

        output_path = cfg.get("output_path", "./test_data.pkl")
        step_output_path = cfg.get("step_output_path", "./step_test_data.pkl")
        if os.path.exists(output_path) and not cfg.get("rerun", False):
            # load eval data
            eval_dataframe = pd.read_pickle(output_path)
            # add current data to dataframes list so it will be concatenated to new data
            dataframes.append(eval_dataframe)
            # get only rows with current exp name
            eval_dataframe = eval_dataframe.loc[
                eval_dataframe["Experiment"] == exp_path.name
            ]
            # if the current exp name is not in past evals, skip looking
            if not eval_dataframe.empty:
                # form ckpt_data tuples
                ckpt_data_columns = [
                    "Seed",
                    "Checkpoint",
                    "Checkpoint Path",
                    "Last Checkpoint",
                ]
                past_eval_data = set(
                    eval_dataframe[ckpt_data_columns].itertuples(index=False, name=None)
                )
                # remove seeds and ckpts already ran
                ckpt_data = sorted(list(set(ckpt_data).difference(past_eval_data)))

        if cfg.get("all_checkpoints", True):
            print(
                "The 'all_checkpoints' flag is True, so every checkpoint will be run."
            )
        else:
            print(
                "The 'all_checkpoints' flag is False, so only the last checkpoint will be run."
            )

        # select certain seeds
        ckpts_seed = cfg.get('ckpts_seed', None)
        ckpts = cfg.get('ckpts', None)
        if ckpts_seed and ckpts:
            new_ckpts = []
            for item in ckpt_data:
                if item[0] == ckpts_seed and item[1] in ckpts:
                    new_ckpts.append(item)
            # ckpt_data = new_ckpts
            reverse = cfg.get('reverse_ckpts', False)
            if reverse:
                ckpt_data = list(reversed(new_ckpts))
            else:
                ckpt_data = new_ckpts


        for _, ckpt in enumerate(ckpt_data):
            # if we only want the last checkpoint, skip if it isn't last one
            if not cfg.get("all_checkpoints", True) and not ckpt[3]:
                continue

            # Load the checkpoint configuration
            checkpoint_path = ckpt[2]
            ckpt_cfg = OmegaConf.load(
                checkpoint_path.parent.parent.parent / ".hydra" / "config.yaml"
            )

            with open_dict(cfg):
                cfg.checkpoint_path = checkpoint_path
                capture_video = getattr(cfg.env, "capture_video", True)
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
                        os.path.basename(checkpoint_path.parent.parent.parent),
                        os.path.basename(checkpoint_path.parent.parent),
                        "evaluation",
                    )
                )
                ckpt_cfg.run_name = str(run_name)
                ckpt_cfg.ckpt_num = ckpt[1]
                ckpt_cfg.last_ckpt = ckpt[3]
                ckpt_cfg.timestamp = timestamp

                # ckpt_cfg.algo.player.action_strategy = {
                #     "class_name": "GreedyImaginationActionStrategy",
                #     "config": {
                #         "recurrent_state_size": "${algo.world_model.recurrent_model.recurrent_state_size}",
                #         "stochastic_size": "${algo.world_model.stochastic_size}",
                #         "discrete_size": "${algo.world_model.discrete_size}",
                #     },
                # }

            # Check the validity of the configuration and run the evaluation
            check_configs_evaluation(ckpt_cfg)

            ckpt_cfg = dotdict(
                OmegaConf.to_container(ckpt_cfg, resolve=True, throw_on_missing=True)
            )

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


            # REWARD SCALE EXPERIMENT
            # Load and loop through reward scale configurations
            dataframes = []
            import csv
            import copy

            if ckpt_cfg['env']['id'] == 'MODocking-v0':
                # reward_config_path = "/opt/project/dreamer_vfd/configs/reward/docking.csv"
                reward_config_path = "/opt/project/dreamer_vfd/configs/reward/docking_negatives.csv"
            else:
                # reward_config_path = "/opt/project/dreamer_vfd/configs/reward/inspection_oob.csv"
                reward_config_path = "/opt/project/dreamer_vfd/configs/reward/inspection_oob_negatives.csv"

            # Open and read the CSV
            with open(reward_config_path, mode="r", newline="", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)  # Reads rows as dictionaries keyed by column names

                # Loop through each row
                row_num = 0
                for row in reader:
                    row_num += 1
                    ckpt_cfg_copy = copy.deepcopy(ckpt_cfg)

                    if ckpt_cfg['env']['id'] == 'MODocking-v0':
                        # DOCKING
                        ckpt_cfg_copy['env']['component_reward_config']['distance_pivot_reward']['scale'] = float(row['distance_pivot'])
                        ckpt_cfg_copy['env']['component_reward_config']['delta_v_reward']['scale'] = float(row['delta_v'])
                        ckpt_cfg_copy['env']['component_reward_config']['velocity_constraint_reward']['scale'] = float(row['velocity_constraint'])
                        ckpt_cfg_copy['env']['component_reward_config']['docking_success_reward']['scale'] = float(row['docking_success'])
                        ckpt_cfg_copy['env']['component_reward_config']['timeout_reward']['scale'] = float(row['timeout'])
                        ckpt_cfg_copy['env']['component_reward_config']['crash_reward']['scale'] = float(row['crash'])
                        ckpt_cfg_copy['env']['component_reward_config']['out_of_bounds_reward']['scale'] = float(row['out_of_bounds'])
                    else:
                        # INSPECTION OOB
                        ckpt_cfg_copy['env']['component_reward_config']['points_reward']['scale'] = float(row['inspection'])
                        ckpt_cfg_copy['env']['component_reward_config']['deltav_reward']['scale'] = float(row['fuel'])
                        ckpt_cfg_copy['env']['component_reward_config']['success_reward']['scale'] = float(row['success'])
                        ckpt_cfg_copy['env']['component_reward_config']['crash_reward']['scale'] = float(row['crash'])
                        ckpt_cfg_copy['env']['component_reward_config']['max_dist_reward']['scale'] = float(row['max_dist'])

                    ckpt_cfg_copy['env']['wrapper']['reward_config'] = ckpt_cfg_copy['env']['component_reward_config']
                    if ckpt_cfg_copy['algo']['player']['action_strategy']['class_name'] == 'CEM':
                        ckpt_cfg_copy['algo']['player']['action_strategy']['config']['component_reward_config'] = ckpt_cfg_copy['env']['component_reward_config']
                        ckpt_cfg_copy['action_strategy']['config']['component_reward_config'] = ckpt_cfg_copy['env']['component_reward_config']


                    task = importlib.import_module("dreamer_vfd.dreamer_v3_eval.evaluate")
                    command = task.__dict__["evaluate"]
                    checkpoint_dataframe, step_dataframe = fabric.launch(command, ckpt_cfg_copy, state)
                    dataframes.append(checkpoint_dataframe)
                    # step_dataframes.append(step_dataframe)

                # dataframe = pd.concat([checkpoint_dataframe], ignore_index=True)
                dataframe = pd.concat(dataframes, ignore_index=True)
                # dataframe.to_pickle(output_path)
                dataframe.to_pickle(output_path + '_' + str(ckpts_seed) + '_' + str(ckpt[1]) + '.pkl')
                # step_dataframe.to_pickle(step_output_path)

    # Call high level evaluation function
    evaluation()  # pylint: disable=E1120
