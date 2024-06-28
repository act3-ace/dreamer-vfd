"""
Module to define and calculate the accuracy of agent's plan wrt to predicted actions, obs, rewards, and values.
Function(s) should take in eval episode number and timestep to assess and output the error for each component
of the agent's plan.
"""

import pickle
import torch


def calculate_plan_accuracy(eval_data_path: str, episode: int = 0, step: int = 0):
    # compare agent's prediction to actual trajectory

    # load in eval data
    with open(eval_data_path, "rb") as file:
        eval_data = pickle.load(file)
    assert "Trajectory" in eval_data.columns
    assert "VisualizeTrajectory" in eval_data.columns

    # retreave plan and trajectory from data
    plan = eval_data["VisualizeTrajectory"][episode][step]
    traj = eval_data["Trajectory"][episode][step]

    # compare obs
    cumulative_plan_error = {}
    final_plan_error = {}

    for _ in range(len(plan)):
        # compare actions

        # compare rewards
        # compare values
        ...

if __name__ == "__main__":
    eval_data_path = "/home/john/AFRL/vfd/dreamer-vfd/logs/runs/dreamer_vfd/SingleAgentInspectionEnv-v0/baseline/eval_data.pkl"
    step = 0
    plan_errors = calculate_plan_accuracy(eval_data_path, episode=0, step=step)
    print(plan_errors)