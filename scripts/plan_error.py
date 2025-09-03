# """
# Module to define and calculate the accuracy of agent's plan wrt to predicted actions, obs, rewards, and values.
# Function(s) should take in eval episode number and timestep to assess and output the error for each component
# of the agent's plan.
# """

# import pickle
# import numpy as np
# import torch


# # Calculate error between model output and target vector
# def euclidean_distance(output, target):
#     return np.sqrt(np.sum((output - target) ** 2))

# # Calculate square error
# def square_error(output, target):
#     return np.sum((output - target) ** 2)

# def calculate_plan_accuracy(eval_data_path: str, episode: int = 0, step: int = 0):
#     # compare agent's prediction to actual trajectory

#     # load in eval data
#     with open(eval_data_path, "rb") as file:
#         eval_data = pickle.load(file)
#     assert "plan" in eval_data.columns
#     assert "trajectory" in eval_data.columns

#     # retreave plan and trajectory from data
#     plan = eval_data["plan"][episode][step]
#     traj = eval_data["trajectory"][episode]

#     # compare obs
#     cumulative_plan_error = {}
#     final_plan_error = {}

#     for timestep in range(plan['imagined_obs'].shape[0]):
#         # compare actions
#         # reshaping CEM visualization data
#         img_actions = plan['imagined_actions'].view(16, 3)[timestep].cpu().numpy()
#         actions = traj[step+timestep]['actions'].view(3).cpu().numpy()
#         actions_dist = euclidean_distance(img_actions, actions)
#         # actions_square = square_error(img_actions, actions)
#         final_plan_error['actions_dist'] = actions_dist
#         # final_plan_error['actions_square'] = actions_square
#         if 'actions_dist' in cumulative_plan_error:
#             cumulative_plan_error['actions_dist'] = cumulative_plan_error['actions_dist'] + actions_dist
#             # cumulative_plan_error['actions_error'] = np.sum(cumulative_plan_error['actions_dist'], actions_dist)
#         else:
#             cumulative_plan_error['actions_dist'] = actions_dist
#         # compare obs
#         img_obs = plan['imagined_obs'].view(16,11)[timestep].cpu().numpy()
#         obs = traj[step+timestep]['obs'].view(11).cpu().numpy()
#         obs_dist = euclidean_distance(img_obs, obs)
#         obs_square = square_error(img_obs, obs)
#         final_plan_error['obs_dist'] = obs_dist
#         if 'obs_dist' in cumulative_plan_error:
#             cumulative_plan_error['obs_dist'] = cumulative_plan_error['obs_dist'] + obs_dist
#         else:
#             cumulative_plan_error['obs_dist'] = obs_dist
#         # compare rewards
#         img_rewards_dict = plan['imagined_rewards']
#         rewards_dict = traj[step+timestep]['rewards']
#         for component, reward in img_rewards_dict.items():
#             if component == "original_rewards":
#                 break
#             img_rewards = reward[timestep].view(1).cpu().numpy()
#             rewards = rewards_dict[component].view(1).cpu().numpy()
#             reward_dist = euclidean_distance(img_rewards, rewards)
#             reward_square = square_error(img_rewards, rewards)
#             error_string = f"{component}_dist"
#             final_plan_error[error_string] = reward_dist
#             if error_string in cumulative_plan_error:
#                 cumulative_plan_error[error_string] = cumulative_plan_error[error_string] + reward_dist
#             else:
#                 cumulative_plan_error[error_string] = reward_dist

#         # compare values
#         img_values_dict = plan['imagined_values']
#         values_dict = traj[step+timestep]['values']
#         for component, reward in img_values_dict.items():
#             img_values = reward[timestep].view(1).cpu().numpy()
#             values = values_dict[component].view(1).cpu().numpy()
#             value_dist = euclidean_distance(img_values, values)
#             value_square = square_error(img_values, values)
#             error_string = f"{component}_value_dist"
#             final_plan_error[error_string] = value_dist
#             if error_string in cumulative_plan_error:
#                 cumulative_plan_error[error_string] = cumulative_plan_error[error_string] + value_dist
#             else:
#                 cumulative_plan_error[error_string] = value_dist

#     return cumulative_plan_error, final_plan_error


# def calculate_stats(eval_data):
#     pass


# def calculate_plan_error(eval_data, episode: int = 0, step: int = 0):
#     # Compute actual state values based on trajectory rewards
#     # self.compute_values()

#     # compare agent's prediction to actual trajectory



#     # retreave plan and trajectory from data
#     plans = eval_data["plan"]
#     trajectory = eval_data["trajectory"][episode]

#     plan = eval_data["plan"][episode][step]
#     traj = eval_data["trajectory"][episode]

#     # Initialize error dicts
#     cumulative_plan_errors = {}
#     final_plan_errors = {}
#     plan_depth = min(1, plans[0]['imagined_actions'].shape[-2])

#     # Compare plans to actual trajectories at each step in episode
#     for timestep, plan in plans.items():
#         for plan_timestep in range(plan_depth):
#             # compare actions
#             if timestep+plan_timestep >= len(trajectory):
#                 # plan depth past episode end
#                 break
#             final_plan_step = plan_timestep+1 == plan_depth or timestep+plan_timestep+1 >= len(trajectory)
#             img_actions = plan['imagined_actions'].squeeze()[plan_timestep].cpu().numpy()
#             actions = trajectory[timestep+plan_timestep]['actions'][0]
#             actions_dist = euclidean_distance(img_actions, actions)
#             if final_plan_step:
#                 # calculate error at final timestep in plan
#                 if 'actions_dist' in final_plan_errors:
#                     final_plan_errors['actions_dist'] = final_plan_errors['actions_dist'] + actions_dist
#                 else:
#                     final_plan_errors['actions_dist'] = actions_dist
#             if 'actions_dist' in cumulative_plan_errors:
#                 cumulative_plan_errors['actions_dist'] = cumulative_plan_errors['actions_dist'] + actions_dist
#             else:
#                 cumulative_plan_errors['actions_dist'] = actions_dist

#             # compare obs
#             img_obs = plan['imagined_obs'].squeeze()[plan_timestep+1].cpu().numpy()
#             obs = trajectory[timestep+plan_timestep]['obs'].cpu().numpy()
#             obs_dist = euclidean_distance(img_obs, obs)
#             if final_plan_step:
#                 # calculate error at final timestep in plan
#                 if 'obs_dist' in final_plan_errors:
#                     final_plan_errors['obs_dist'] = final_plan_errors['obs_dist'] + obs_dist
#                 else:
#                     final_plan_errors['obs_dist'] = obs_dist
#             if 'obs_dist' in cumulative_plan_errors:
#                 cumulative_plan_errors['obs_dist'] = cumulative_plan_errors['obs_dist'] + obs_dist
#             else:
#                 cumulative_plan_errors['obs_dist'] = obs_dist

#             # compare rewards
#             img_rewards_dict = plan['imagined_rewards']
#             rewards_dict = trajectory[timestep+plan_timestep]['rewards']
#             for component, reward in img_rewards_dict.items():
#                 img_rewards = reward[plan_timestep].squeeze().cpu().numpy()
#                 rewards = np.array([rewards_dict[component]], dtype=img_rewards.dtype)
#                 reward_dist = euclidean_distance(img_rewards, rewards)
#                 error_string = f"{component}_dist"
#                 if final_plan_step:
#                     # calculate error at final timestep in plan
#                     if error_string in final_plan_errors:
#                         final_plan_errors[error_string] = final_plan_errors[error_string] + reward_dist
#                     else:
#                         final_plan_errors[error_string] = reward_dist
#                 if error_string in cumulative_plan_errors:
#                     cumulative_plan_errors[error_string] = cumulative_plan_errors[error_string] + reward_dist
#                 else:
#                     cumulative_plan_errors[error_string] = reward_dist

#             # compare values
#             img_values_dict = plan['imagined_values']
#             values_dict = trajectory[timestep+plan_timestep]['values']
#             for component, reward in img_values_dict.items():
#                 img_values = reward[plan_timestep].squeeze().cpu().numpy()
#                 values = np.array([values_dict[component]], dtype=img_values.dtype)
#                 value_dist = euclidean_distance(img_values, values)
#                 error_string = f"{component}_value_dist"
#                 if final_plan_step:
#                     # calculate error at final timestep in plan
#                     if error_string in final_plan_errors:
#                         final_plan_errors[error_string] = final_plan_errors[error_string] + value_dist
#                     else:
#                         final_plan_errors[error_string] = value_dist
#                 if error_string in cumulative_plan_errors:
#                     cumulative_plan_errors[error_string] = cumulative_plan_errors[error_string] + value_dist
#                 else:
#                     cumulative_plan_errors[error_string] = value_dist

#     # normalize error by episode length
#     for key, error in cumulative_plan_errors.items():
#         cumulative_plan_errors[key] = error / ((step-1)*plan_depth)
#     for key, error in final_plan_errors.items():
#         final_plan_errors[key] = error / (step-1)

#     return cumulative_plan_errors, final_plan_errors

# ### Multiple eval data files parse

# import os
# import re

# def find_files_with_suffix(directory_path, suffix):
#     regex = re.compile(suffix)
#     matching_files = []
#     for filename in os.listdir(directory_path):
#         if regex.search(filename):
#             full_path = os.path.join(directory_path, filename)
#             if os.path.isfile(full_path):
#                 matching_files.append(full_path)
#     return matching_files

# if __name__ == "__main__":

#     # eval data paths
#     eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_cem/"
#     # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_dvfd/eval_data_\d+_500000.pkl"
#     # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_mppi/eval_data_\d+_500000.pkl"
#     # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_cem/eval_data_\d+_500000.pkl"
#     # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_mppi/eval_data_\d+_500000.pkl"
#     # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection-3dof_dvfd/eval_data_\d+_500000.pkl"

#     suffix = "eval_data_\d+_500000.pkl"
#     paths = find_files_with_suffix(eval_data_path, suffix)

#     for path in paths:

#         # load in eval data
#         with open(path, "rb") as file:
#             eval_data = pickle.load(file)
#         assert "plan" in eval_data.columns
#         assert "trajectory" in eval_data.columns


#         # collect mean, std_dev, range, num_steps,
#         trajectory_stats = calculate_stats(eval_data)



#     for path in paths:
#         # load in eval data
#         with open(path, "rb") as file:
#             eval_data = pickle.load(file)
#         assert "plan" in eval_data.columns
#         assert "trajectory" in eval_data.columns

#         episode = 0
#         step = 0
#         plan_errors = calculate_plan_error(eval_data, episode=episode, step=step)


#         # TODO: convert errors to dataframes, save as CSV

#         # error_save_path = f"plan_errors_inspection_ep{episode}_step{step}.pkl"
#         # pickle.dump(plan_errors, error_save_path)
#         # print(plan_errors)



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

# def square_error(output, target):
#     return np.sum((output - target) ** 2)


# # ---------- Normalization ----------
# def z_score(x, mean, std):
#     std_safe = np.where(std == 0, 1.0, std)  # avoid div by zero
#     return (x - mean) / std_safe

# def range_norm(x, min_val, max_val):
#     rng = max_val - min_val
#     rng_safe = np.where(rng == 0, 1.0, rng)
#     return (x - min_val) / rng_safe


# # ---------- Global Statistics ----------
# def collect_global_stats(paths):
#     """Collect per-element statistics (mean, std, min, max) across ALL files."""
#     obs_list, act_list = [], []
#     reward_dict, value_dict = {}, {}

#     for path in paths:
#         with open(path, "rb") as f:
#             eval_data = pickle.load(f)

#         for episode in eval_data["Trajectory"]:
#             for step in episode:
#                 obs_list.append(step["obs"].cpu().numpy())
#                 act_list.append(step["actions"].cpu().numpy())

#                 for comp, r in step["rewards"].items():
#                     reward_dict.setdefault(comp, []).append(r.cpu().numpy())

#                 for comp, v in step["values"].items():
#                     value_dict.setdefault(comp, []).append(v.cpu().numpy())

#     stats = {
#         "obs": {},
#         "actions": {},
#         "rewards": {},
#         "values": {},
#     }

#     obs_arr = np.stack(obs_list)
#     act_arr = np.stack(act_list)

#     stats["obs"]["mean"] = obs_arr.mean(axis=0)
#     stats["obs"]["std"] = obs_arr.std(axis=0)
#     stats["obs"]["min"] = obs_arr.min(axis=0)
#     stats["obs"]["max"] = obs_arr.max(axis=0)

#     stats["actions"]["mean"] = act_arr.mean(axis=0)
#     stats["actions"]["std"] = act_arr.std(axis=0)
#     stats["actions"]["min"] = act_arr.min(axis=0)
#     stats["actions"]["max"] = act_arr.max(axis=0)

#     for comp, arrs in reward_dict.items():
#         arr = np.stack(arrs)
#         stats["rewards"][comp] = {
#             "mean": arr.mean(axis=0),
#             "std": arr.std(axis=0),
#             "min": arr.min(axis=0),
#             "max": arr.max(axis=0),
#         }

#     for comp, arrs in value_dict.items():
#         arr = np.stack(arrs)
#         stats["values"][comp] = {
#             "mean": arr.mean(axis=0),
#             "std": arr.std(axis=0),
#             "min": arr.min(axis=0),
#             "max": arr.max(axis=0),
#         }

#     return stats


# ---------- Plan Error with Normalization ----------
def calculate_plan_error(eval_data, stats, norm="zscore", episode: int = 0, step: int = 0, docking: bool = True):
    """Compute normalized Euclidean distances between plan and trajectory."""
    plan = eval_data["Plan"][episode][step]
    trajectory = eval_data["Trajectory"][episode]

    cumulative_plan_errors = {}
    final_plan_errors = {}

    plan_depth = max(1, plan['imagined_actions'].shape[-2])

    # def normalize(x, mean, std, minv, maxv):
    #     if norm == "zscore":
    #         return z_score(x, mean, std)
    #     elif norm == "range":
    #         return range_norm(x, minv, maxv)
    #     else:
    #         return x

    # for timestep, plan in plans.items():
    for plan_timestep in range(plan_depth):
        if step + plan_timestep >= len(trajectory):
            break

        final_step = (plan_timestep + 1 == plan_depth or
                        step + plan_timestep + 1 >= len(trajectory))

        # ---- Actions ----
        img_actions = plan['imagined_actions'].squeeze()[plan_timestep].cpu().numpy()
        actions = trajectory[step+plan_timestep]['actions'].cpu().numpy()

        # img_actions = normalize(img_actions, stats["actions"]["mean"], stats["actions"]["std"],
        #                         stats["actions"]["min"], stats["actions"]["max"])
        # actions = normalize(actions, stats["actions"]["mean"], stats["actions"]["std"],
        #                     stats["actions"]["min"], stats["actions"]["max"])

        dist = euclidean_distance(img_actions, actions)
        if final_step:
            final_plan_errors["actions_dist"] = final_plan_errors.get("actions_dist", 0) + dist
        cumulative_plan_errors["actions_dist"] = cumulative_plan_errors.get("actions_dist", 0) + dist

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
            if final_step:
                final_plan_errors["obs_pos_dist"] = final_plan_errors.get("obs_pos_dist", 0) + dist
            cumulative_plan_errors["obs_pos_dist"] = cumulative_plan_errors.get("obs_pos_dist", 0) + dist
            # velocity
            dist = euclidean_distance(img_vel, vel)
            if final_step:
                final_plan_errors["obs_vel_dist"] = final_plan_errors.get("obs_vel_dist", 0) + dist
            cumulative_plan_errors["obs_vel_dist"] = cumulative_plan_errors.get("obs_vel_dist", 0) + dist
            # speed
            dist = euclidean_distance(img_speed, speed)
            if final_step:
                final_plan_errors["obs_speed_dist"] = final_plan_errors.get("obs_speed_dist", 0) + dist
            cumulative_plan_errors["obs_speed_dist"] = cumulative_plan_errors.get("obs_speed_dist", 0) + dist
            # velocity limit
            dist = euclidean_distance(img_vel_limit, vel_limit)
            if final_step:
                final_plan_errors["obs_vel_limit_dist"] = final_plan_errors.get("obs_vel_limit_dist", 0) + dist
            cumulative_plan_errors["obs_vel_limit_dist"] = cumulative_plan_errors.get("obs_vel_limit_dist", 0) + dist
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
            if final_step:
                final_plan_errors["obs_pos_dist"] = final_plan_errors.get("obs_pos_dist", 0) + dist
            cumulative_plan_errors["obs_pos_dist"] = cumulative_plan_errors.get("obs_pos_dist", 0) + dist
            # velocity
            dist = euclidean_distance(img_vel, vel)
            if final_step:
                final_plan_errors["obs_vel_dist"] = final_plan_errors.get("obs_vel_dist", 0) + dist
            cumulative_plan_errors["obs_vel_dist"] = cumulative_plan_errors.get("obs_vel_dist", 0) + dist
            # sun angle
            dist = euclidean_distance(img_sun_angle, sun_angle)
            if final_step:
                final_plan_errors["obs_sun_angle_dist"] = final_plan_errors.get("obs_sun_angle_dist", 0) + dist
            cumulative_plan_errors["obs_sun_angle_dist"] = cumulative_plan_errors.get("obs_sun_angle_dist", 0) + dist
            # points
            dist = euclidean_distance(img_points, points)
            if final_step:
                final_plan_errors["obs_points_dist"] = final_plan_errors.get("obs_points_dist", 0) + dist
            cumulative_plan_errors["obs_points_dist"] = cumulative_plan_errors.get("obs_points_dist", 0) + dist
            # cluster
            dist = euclidean_distance(img_cluster, cluster)
            if final_step:
                final_plan_errors["obs_cluster_dist"] = final_plan_errors.get("obs_cluster_dist", 0) + dist
            cumulative_plan_errors["obs_cluster_dist"] = cumulative_plan_errors.get("obs_cluster_dist", 0) + dist

        # img_obs = normalize(img_obs, stats["obs"]["mean"], stats["obs"]["std"],
        #                     stats["obs"]["min"], stats["obs"]["max"])
        # obs = normalize(obs, stats["obs"]["mean"], stats["obs"]["std"],
        #                 stats["obs"]["min"], stats["obs"]["max"])


        # ---- Rewards ----
        img_rewards_dict = plan['imagined_rewards']
        rewards_dict = trajectory[step+plan_timestep]['rewards']
        dist = 0.0
        for comp, reward in img_rewards_dict.items():
            img_r = reward[plan_timestep+1].squeeze().cpu().numpy()
            r = np.array([rewards_dict[comp]], dtype=img_r.dtype)

            # img_r = normalize(img_r, stats["rewards"][comp]["mean"], stats["rewards"][comp]["std"],
            #                   stats["rewards"][comp]["min"], stats["rewards"][comp]["max"])
            # r = normalize(r, stats["rewards"][comp]["mean"], stats["rewards"][comp]["std"],
            #               stats["rewards"][comp]["min"], stats["rewards"][comp]["max"])

            dist += euclidean_distance(img_r, r)
            # key = f"{comp}_dist"
        if final_step:
            final_plan_errors["rewards"] = final_plan_errors.get("rewards", 0) + dist
        cumulative_plan_errors["rewards"] = cumulative_plan_errors.get("rewards", 0) + dist

        # ---- Values ----
        img_values_dict = plan['imagined_values']
        values_dict = trajectory[step+plan_timestep]['values']
        dist = 0.0
        for comp, reward in img_values_dict.items():
            img_v = reward[plan_timestep+1].squeeze().cpu().numpy()
            v = np.array([values_dict[comp]], dtype=img_v.dtype)

            # img_v = normalize(img_v, stats["values"][comp]["mean"], stats["values"][comp]["std"],
            #                   stats["values"][comp]["min"], stats["values"][comp]["max"])
            # v = normalize(v, stats["values"][comp]["mean"], stats["values"][comp]["std"],
            #               stats["values"][comp]["min"], stats["values"][comp]["max"])

            dist += euclidean_distance(img_v, v)
            # key = f"{comp}_value_dist"
        if final_step:
            final_plan_errors["values"] = final_plan_errors.get("values", 0) + dist
        cumulative_plan_errors["values"] = cumulative_plan_errors.get("values", 0) + dist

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
        "docking_cem": "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_cem/",
        "docking_dvfd": "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_dvfd/",
        "docking_mppi": "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_mppi/",
        "inspection_cem": "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_cem/",
        "inspection_dvfd": "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_mppi/",
        "inspection_mppi": "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection-3dof_dvfd/",
    }
    # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_cem/"
    # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_dvfd/eval_data_\d+_500000.pkl"
    # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/docking/docking_mppi/eval_data_\d+_500000.pkl"
    # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_cem/eval_data_\d+_500000.pkl"
    # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection_mppi/eval_data_\d+_500000.pkl"
    # eval_data_path = "/data/petabyte/dreamer_vfd/dvfd_paper_data/3dof_inspection/inspection-3dof_dvfd/eval_data_\d+_500000.pkl"


    # # DEBUGGING
    # eval_data_path = "/opt/project/test_data"
    for name, eval_data_path in paths.items():

        paths = find_files_with_suffix(eval_data_path, suffix)

        print(f"Found {len(paths)} files")

        # # 1. Collect global stats across ALL files
        # stats = collect_global_stats(paths)

        # 2. Compute errors with normalization
        all_errors_z = []
        # all_errors_range = []
        for path in paths:
            with open(path, "rb") as f:
                eval_data = pickle.load(f)

            eval_data = eval_data.reset_index(drop=True)
            for episode in range(0,len(eval_data)):

                for step in range(0,len(eval_data['Trajectory'][episode])):

                    cum_err, final_err = calculate_plan_error(eval_data, None, norm="zscore", episode=episode, step=step, docking=True)
                    all_errors_z.append((cum_err, final_err, path, episode, step))

                    # cum_err, final_err = calculate_plan_error(eval_data, None, norm="range", episode=episode, step=step)
                    # all_errors_range.append((cum_err, final_err, path, episode, step))

        # 3. Save DataFrame
        dfz = errors_to_dataframe(all_errors_z)
        dfz.to_pickle(f"{name}_plan_errors.pkl")

        # dfrange = errors_to_dataframe(all_errors_range)
        # dfrange.to_pickle("plan_errors_range.pkl")
        print(f"Saved errors for {name}")
