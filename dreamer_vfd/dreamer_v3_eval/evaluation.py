import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
import os
from sheeprl.cli import check_configs_evaluation, eval_algorithm


@hydra.main(version_base="1.13", config_path="../configs", config_name="eval_config")
def evaluation(cfg: DictConfig):
    # run evaluation assay
    for ckpt_path in cfg.checkpoint_paths:
        for seed in cfg.seeds:
            for episode_num in range(0, cfg.eps_per_seed):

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

                # Check the validity of the configuration and run the evaluation
                check_configs_evaluation(ckpt_cfg)
                eval_algorithm(ckpt_cfg)
