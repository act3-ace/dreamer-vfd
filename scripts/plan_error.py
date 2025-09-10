import pickle
import numpy as np
import torch
import os
import re
import pandas as pd
from sheeprl.utils.distribution import (
    MSEDistribution,
    OneHotCategoricalValidateArgs,
    SymlogDistribution,
    TwoHotEncodingDistribution,
)


# ---------- Distance helpers ----------
def euclidean_distance(output, target):
    return np.sqrt(np.sum((output - target) ** 2))


# ---------- Plan Error with Normalization ----------
def calculate_plan_error(eval_data, episode: int = 0, step: int = 0, docking: bool = True):
    """Compute normalized Euclidean distances between plan and trajectory."""
    plan = eval_data["Plan"][episode][step]
    trajectory = eval_data["Trajectory"][episode]

    cumulative_plan_errors = {}
    final_plan_errors = {}

    plan_depth = max(1, plan['imagined_actions'].shape[-2])
    step_count = 0

    # for timestep, plan in plans.items():
    for plan_timestep in range(plan_depth):
        step_count += 1

        if step + plan_timestep >= len(trajectory):
            break

        final_step = (plan_timestep + 1 == plan_depth or
                        step + plan_timestep + 1 >= len(trajectory))

        # ---- Actions ----
        img_actions = plan['imagined_actions'].squeeze()[plan_timestep].cpu().numpy()
        actions = trajectory[step+plan_timestep]['actions'].cpu().numpy()

        dist = euclidean_distance(img_actions, actions)
        cumulative_plan_errors["actions_dist"] = cumulative_plan_errors.get("actions_dist", 0) + dist
        if final_step:
            final_plan_errors["actions_dist"] = final_plan_errors.get("actions_dist", 0) + dist
            cumulative_plan_errors["actions_dist"] = cumulative_plan_errors["actions_dist"] / step_count

        # ---- Observations ----
        img_obs = plan['imagined_obs'].squeeze()[plan_timestep+1].cpu()#.numpy() # need to ensure these are ALIGNED
        # need to decode img obs logits
        img_obs = SymlogDistribution(img_obs, dims=1).mean.numpy()
        obs = trajectory[step+plan_timestep]['obs'].cpu().squeeze().numpy()

        # -- parse obs into segments --
        if docking:
            pos = obs[0:3]
            img_pos = img_obs[0:3]
            vel = obs[3:6]
            img_vel = img_obs[3:6]
            speed = obs[6]
            img_speed = img_obs[6]
            vel_limit = obs[7]
            img_vel_limit = img_obs[7]
            # position
            dist = euclidean_distance(img_pos, pos)
            cumulative_plan_errors["obs_pos_dist"] = cumulative_plan_errors.get("obs_pos_dist", 0) + dist
            if final_step:
                final_plan_errors["obs_pos_dist"] = final_plan_errors.get("obs_pos_dist", 0) + dist
                cumulative_plan_errors["obs_pos_dist"] = cumulative_plan_errors["obs_pos_dist"] / step_count

            # velocity
            dist = euclidean_distance(img_vel, vel)
            cumulative_plan_errors["obs_vel_dist"] = cumulative_plan_errors.get("obs_vel_dist", 0) + dist
            if final_step:
                final_plan_errors["obs_vel_dist"] = final_plan_errors.get("obs_vel_dist", 0) + dist
                cumulative_plan_errors["obs_vel_dist"] = cumulative_plan_errors["obs_vel_dist"] / step_count

            # speed
            dist = euclidean_distance(img_speed, speed)
            cumulative_plan_errors["obs_speed_dist"] = cumulative_plan_errors.get("obs_speed_dist", 0) + dist
            if final_step:
                final_plan_errors["obs_speed_dist"] = final_plan_errors.get("obs_speed_dist", 0) + dist
                cumulative_plan_errors["obs_speed_dist"] = cumulative_plan_errors["obs_speed_dist"] / step_count

            # velocity limit
            dist = euclidean_distance(img_vel_limit, vel_limit)
            cumulative_plan_errors["obs_vel_limit_dist"] = cumulative_plan_errors.get("obs_vel_limit_dist", 0) + dist
            if final_step:
                final_plan_errors["obs_vel_limit_dist"] = final_plan_errors.get("obs_vel_limit_dist", 0) + dist
                cumulative_plan_errors["obs_vel_limit_dist"] = cumulative_plan_errors["obs_vel_limit_dist"] / step_count

        else:
            pos = obs[0:3]
            img_pos = img_obs[0:3]
            vel = obs[3:6]
            img_vel = img_obs[3:6]
            sun_angle = obs[6]
            img_sun_angle = img_obs[6]
            points = obs[7]
            img_points = img_obs[7]
            cluster = obs[8:11]
            img_cluster = img_obs[8:11]
            # position
            dist = euclidean_distance(img_pos, pos)
            cumulative_plan_errors["obs_pos_dist"] = cumulative_plan_errors.get("obs_pos_dist", 0) + dist
            if final_step:
                final_plan_errors["obs_pos_dist"] = final_plan_errors.get("obs_pos_dist", 0) + dist
                cumulative_plan_errors["obs_pos_dist"] = cumulative_plan_errors["obs_pos_dist"] / step_count

            # velocity
            dist = euclidean_distance(img_vel, vel)
            cumulative_plan_errors["obs_vel_dist"] = cumulative_plan_errors.get("obs_vel_dist", 0) + dist
            if final_step:
                final_plan_errors["obs_vel_dist"] = final_plan_errors.get("obs_vel_dist", 0) + dist
                cumulative_plan_errors["obs_vel_dist"] = cumulative_plan_errors["obs_vel_dist"] / step_count

            # sun angle
            dist = euclidean_distance(img_sun_angle, sun_angle)
            cumulative_plan_errors["obs_sun_angle_dist"] = cumulative_plan_errors.get("obs_sun_angle_dist", 0) + dist
            if final_step:
                final_plan_errors["obs_sun_angle_dist"] = final_plan_errors.get("obs_sun_angle_dist", 0) + dist
                cumulative_plan_errors["obs_sun_angle_dist"] = cumulative_plan_errors["obs_sun_angle_dist"] / step_count

            # points
            dist = euclidean_distance(img_points, points)
            cumulative_plan_errors["obs_points_dist"] = cumulative_plan_errors.get("obs_points_dist", 0) + dist
            if final_step:
                final_plan_errors["obs_points_dist"] = final_plan_errors.get("obs_points_dist", 0) + dist
                cumulative_plan_errors["obs_points_dist"] = cumulative_plan_errors["obs_points_dist"] / step_count

            # cluster
            dist = euclidean_distance(img_cluster, cluster)
            cumulative_plan_errors["obs_cluster_dist"] = cumulative_plan_errors.get("obs_cluster_dist", 0) + dist
            if final_step:
                final_plan_errors["obs_cluster_dist"] = final_plan_errors.get("obs_cluster_dist", 0) + dist
                cumulative_plan_errors["obs_cluster_dist"] = cumulative_plan_errors["obs_cluster_dist"] / step_count


        # ---- Rewards ----
        img_rewards_dict = plan['imagined_rewards']
        rewards_dict = trajectory[step+plan_timestep]['rewards']
        dist = 0.0
        for comp, reward in img_rewards_dict.items():
            img_r = reward[plan_timestep+1].squeeze().cpu().numpy()
            r = np.array([rewards_dict[comp]], dtype=img_r.dtype)

            dist += euclidean_distance(img_r, r)

        cumulative_plan_errors["rewards"] = cumulative_plan_errors.get("rewards", 0) + dist
        if final_step:
            final_plan_errors["rewards"] = final_plan_errors.get("rewards", 0) + dist
            cumulative_plan_errors["rewards"] = cumulative_plan_errors["rewards"] / step_count


        # ---- Values ----
        img_values_dict = plan['imagined_values']
        values_dict = trajectory[step+plan_timestep]['values']
        dist = 0.0
        for comp, reward in img_values_dict.items():
            img_v = reward[plan_timestep+1].squeeze().cpu().numpy()
            v = np.array([values_dict[comp]], dtype=img_v.dtype)

            dist += euclidean_distance(img_v, v)

        cumulative_plan_errors["values"] = cumulative_plan_errors.get("values", 0) + dist
        if final_step:
            final_plan_errors["values"] = final_plan_errors.get("values", 0) + dist
            cumulative_plan_errors["values"] = cumulative_plan_errors["values"] / step_count


    return cumulative_plan_errors, final_plan_errors


# ---------- File search ----------
def find_files_with_suffix(directory_path, suffix):
    regex = re.compile(suffix)
    matching_files = []
    for filename in os.listdir(directory_path):
        if regex.search(filename):
            full_path = os.path.join(directory_path, filename)
            if os.path.isfile(full_path):
                matching_files.append(full_path)
    return matching_files


# ---------- DataFrame export ----------
def errors_to_dataframe(errors_list):
    """Convert list of (cumulative, final, file, episode, step) into DataFrame."""
    records = []
    for entry in errors_list:
        cum, final, file, ep, step = entry
        cum = {f"cum_{k}": v for k, v in cum.items()}
        final = {f"final_{k}": v for k, v in final.items()}
        record = {"file": file, "episode": ep, "step": step}
        record.update(cum)
        record.update(final)
        records.append(record)
    return pd.DataFrame(records)


# ---------- Main ----------
if __name__ == "__main__":
    suffix = r"eval_data_\d+_500000.pkl"
    paths = {
        # "inspection_cem": "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_cem/",
        # "inspection_dvfd": "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_mppi/",
        # "inspection_mppi": "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection-3dof_dvfd/",


        "docking_mppi": "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_mppi/",
        "docking_dvfd": "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_dvfd/",
        "docking_cem": "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_cem/",
    }
    # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_cem/"
    # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_dvfd/eval_data_\d+_500000.pkl"
    # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_mppi/eval_data_\d+_500000.pkl"
    # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_cem/eval_data_\d+_500000.pkl"
    # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_mppi/eval_data_\d+_500000.pkl"
    # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection-3dof_dvfd/eval_data_\d+_500000.pkl"


    for name, eval_data_path in paths.items():

        is_docking = 'docking' in name

        paths = find_files_with_suffix(eval_data_path, suffix)

        print(f"Found {len(paths)} files")

        # # # DEBUGGING
        # paths = ["/opt/project/test_data/eval_data_0_500000.pkl", "/opt/project/test_data/eval_data_1_500000.pkl"]

        # 2. Compute errors with normalization
        all_errors_z = []
        # all_errors_range = []
        for path in paths:
            with open(path, "rb") as f:
                eval_data = pickle.load(f)

            eval_data = eval_data.reset_index(drop=True)
            for episode in range(0,len(eval_data)):

                for step in range(0,len(eval_data['Trajectory'][episode])):

                    cum_err, final_err = calculate_plan_error(eval_data, episode=episode, step=step, docking=is_docking)
                    all_errors_z.append((cum_err, final_err, path, episode, step))

        # 3. Save DataFrame
        dfz = errors_to_dataframe(all_errors_z)
        dfz.to_pickle(f"{name}_plan_errors.pkl")

        # dfrange = errors_to_dataframe(all_errors_range)
        # dfrange.to_pickle("plan_errors_range.pkl")
        print(f"Saved errors for {name}")
