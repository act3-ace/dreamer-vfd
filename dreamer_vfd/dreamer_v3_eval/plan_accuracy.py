"""
Module to define and calculate the accuracy of agent's plan wrt to predicted actions, obs, rewards, and values.
Function(s) should take in eval episode number and timestep to assess and output the error for each component
of the agent's plan.
"""

import pickle
import numpy as np
import torch


# Calculate error between model output and target vector
def euclidean_distance(output, target):
    return np.sqrt(np.sum((output - target) ** 2))

# Calculate square error
def square_error(output, target):
    return np.sum((output - target) ** 2)

def calculate_plan_accuracy(eval_data_path: str, episode: int = 0, step: int = 0):
    # compare agent's prediction to actual trajectory

    # load in eval data
    with open(eval_data_path, "rb") as file:
        eval_data = pickle.load(file)
    assert "plan" in eval_data.columns
    assert "trajectory" in eval_data.columns

    # retreave plan and trajectory from data
    plan = eval_data["plan"][episode][step]
    traj = eval_data["trajectory"][episode]

    # compare obs
    cumulative_plan_error = {}
    final_plan_error = {}

    for timestep in range(plan['imagined_obs'].shape[0]):
        # compare actions
        # reshaping CEM visualization data
        img_actions = plan['imagined_actions'].view(16, 3)[timestep].cpu().numpy()
        actions = traj[step+timestep]['actions'].view(3).cpu().numpy()
        actions_dist = euclidean_distance(img_actions, actions)
        # actions_square = square_error(img_actions, actions)
        final_plan_error['actions_dist'] = actions_dist
        # final_plan_error['actions_square'] = actions_square
        if 'actions_dist' in cumulative_plan_error:
            cumulative_plan_error['actions_dist'] = cumulative_plan_error['actions_dist'] + actions_dist
            # cumulative_plan_error['actions_error'] = np.sum(cumulative_plan_error['actions_dist'], actions_dist)
        else:
            cumulative_plan_error['actions_dist'] = actions_dist
        # compare obs
        img_obs = plan['imagined_obs'].view(16,11)[timestep].cpu().numpy()
        obs = traj[step+timestep]['obs'].view(11).cpu().numpy()
        obs_dist = euclidean_distance(img_obs, obs)
        obs_square = square_error(img_obs, obs)
        final_plan_error['obs_dist'] = obs_dist
        if 'obs_dist' in cumulative_plan_error:
            cumulative_plan_error['obs_dist'] = cumulative_plan_error['obs_dist'] + obs_dist
        else:
            cumulative_plan_error['obs_dist'] = obs_dist
        # compare rewards
        img_rewards_dict = plan['imagined_rewards']
        rewards_dict = traj[step+timestep]['rewards']
        for component, reward in img_rewards_dict.items():
            if component == "original_rewards":
                break
            img_rewards = reward[timestep].view(1).cpu().numpy()
            rewards = rewards_dict[component].view(1).cpu().numpy()
            reward_dist = euclidean_distance(img_rewards, rewards)
            reward_square = square_error(img_rewards, rewards)
            error_string = f"{component}_dist"
            final_plan_error[error_string] = reward_dist
            if error_string in cumulative_plan_error:
                cumulative_plan_error[error_string] = cumulative_plan_error[error_string] + reward_dist
            else:
                cumulative_plan_error[error_string] = reward_dist

        # compare values
        img_values_dict = plan['imagined_values']
        values_dict = traj[step+timestep]['values']
        for component, reward in img_values_dict.items():
            img_values = reward[timestep].view(1).cpu().numpy()
            values = values_dict[component].view(1).cpu().numpy()
            value_dist = euclidean_distance(img_values, values)
            value_square = square_error(img_values, values)
            error_string = f"{component}_value_dist"
            final_plan_error[error_string] = value_dist
            if error_string in cumulative_plan_error:
                cumulative_plan_error[error_string] = cumulative_plan_error[error_string] + value_dist
            else:
                cumulative_plan_error[error_string] = value_dist

    return cumulative_plan_error, final_plan_error


if __name__ == "__main__":
    eval_data_path = "/home/john/AFRL/vfd/dreamer-vfd/logs/runs/dreamer_vfd/SingleAgentInspectionEnv-v0/baseline/eval_data.pkl"
    episode = 0
    step = 0
    plan_errors = calculate_plan_accuracy(eval_data_path, episode=0, step=step)
    error_save_path = f"plan_errors_inspection_ep{episode}_step{step}.pkl"
    pickle.dump(plan_errors, error_save_path)
    print(plan_errors)

    # TODO: select random episode-step pairs and collect average errors for all (cumulative error must be averaged by traj length)
    # episode-step pairs need to be generated ahead of time (repeatable + constant accross techniques)
    # store error data by experiment / model type
    # plot data in bar chart w error bars
