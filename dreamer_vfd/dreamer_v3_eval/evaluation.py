import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
import os
from sheeprl.cli import check_configs_evaluation#, eval_algorithm
from sheeprl.utils.utils import dotdict
import importlib
from lightning import Fabric
from sheeprl.utils.registry import evaluation_registry
import pandas as pd


def eval_algorithm(cfg: DictConfig):
    """Run the algorithm specified in the configuration.

    Args:
        cfg (DictConfig): the loaded configuration.
    """
    cfg = dotdict(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))

    # TODO: change the number of devices when FSDP will be supported
    accelerator = cfg.fabric.get("accelerator", "auto")
    fabric: Fabric = hydra.utils.instantiate(
        cfg.fabric, accelerator=accelerator, devices=1, num_nodes=1, _convert_="all"
    )

    # Load the checkpoint
    state = fabric.load(cfg.checkpoint_path)

    # Given the algorithm's name, retrieve the module where
    # 'cfg.algo.name'.py is contained; from there retrieve the
    # `register_algorithm`-decorated entrypoint;
    # the entrypoint will be launched by Fabric with `fabric.launch(entrypoint)`
    module = None
    entrypoint = None
    algo_name = cfg.algo.name
    for _module, _algos in evaluation_registry.items():
        for _algo in _algos:
            if algo_name == _algo["name"]:
                module = _module
                entrypoint = _algo["entrypoint"]
                break
    if module is None:
        raise RuntimeError(f"Given the algorithm named `{algo_name}`, no module has been found to be imported.")
    if entrypoint is None:
        raise RuntimeError(
            f"Given the module and algorithm named `{module}` and `{algo_name}` respectively, "
            "no entrypoint has been found to be imported."
        )
    task = importlib.import_module(f"{module}.evaluate")
    command = task.__dict__[entrypoint]
    metrics = fabric.launch(command, cfg, state)
    return metrics

@hydra.main(version_base="1.13", config_path="../configs", config_name="eval_config")
def evaluation(cfg: DictConfig):
    # run evaluation assay
    data = []
    for ckpt_path in cfg.checkpoint_paths:
        for seed in cfg.seeds:
            # TODO: seed everything (fabric)
            for episode_num in range(0, cfg.eps_per_seed):
                # TODO: reset env

                # collect evaluation episode data
                column_headers = ["experiment_name", "checkpoint_path", "seed", "episode_number"]
                row = [cfg.name, ckpt_path, seed, episode_num]

                # Load the checkpoint configuration
                checkpoint_path = Path(ckpt_path)
                ckpt_cfg = OmegaConf.load(checkpoint_path.parent.parent.parent / ".hydra" / "config.yaml")

                # Merge the two configs
                from omegaconf import open_dict

                with open_dict(cfg):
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

                # set seed
                ckpt_cfg.seed = seed
                ckpt_cfg.name = f"{ckpt_path}-seed:{seed}-episode:{episode_num}"

                # Check the validity of the configuration and run the evaluation episode
                check_configs_evaluation(ckpt_cfg)
                episode_metrics = eval_algorithm(ckpt_cfg)

                # store metrics
                for metric in episode_metrics:
                    value = metric.get_results()
                    if isinstance(value, dict):
                        # TODO: debug
                        names = [metric.name + "." + k for k, v in value.items()]
                        values = [v for k, v in value.items()]
                        column_headers.append(names)
                        row.append(values)
                    else:
                        column_headers.append(metric.name)
                        row.append(value)

                data.append(row)

    # create experiment dataframe
    dataframe = pd.DataFrame(data, columns=column_headers)
    dataframe.to_pickle("./test_data.pkl")

