"""
This module defines extensions to the safe-autonomy-sims gymnasiums which conform to mo-gymnasium API.
Author: John McCarroll
"""


from safe_autonomy_sims.gym.inspection.inspection_v0 import InspectionEnv
import safe_autonomy_sims.gym.inspection.reward as r
import safe_autonomy_sims.gym.docking.reward as docking_r
import safe_autonomy_sims.gym.docking.utils as docking_util
from safe_autonomy_sims.gym.inspection.sixdof_inspection_v0 import WeightedSixDofInspectionEnv
from safe_autonomy_sims.gym.inspection.utils import closest_fft_distance
from safe_autonomy_sims.gym.inspection.weighted_inspection_v0 import WeightedInspectionEnv
from safe_autonomy_sims.gym.docking.docking_v0 import DockingEnv
from safe_autonomy_sims.gym.docking.utils import v_limit
import safe_autonomy_sims.gym.docking.reward as dr
import numpy as np
import safe_autonomy_sims.gym.inspection.utils as utils


class MOInspectionEnv(InspectionEnv):
    # obs normalization
    # def _get_obs(self):
    #     obs = self.observation_space.sample()
    #     # adding normalization
    #     obs[:3] = self.deputy.position / 100
    #     obs[3:6] = self.deputy.velocity / 0.5
    #     obs[6] = self.sun.theta
    #     # obs[7] = self.chief.inspection_points.get_num_points_inspected() / 100
    #     obs[8:11] = self.chief.inspection_points.kmeans_find_nearest_cluster(
    #         camera=self.deputy.camera, sun=self.sun
    #     )
    #     return obs

    def _get_reward(self):
        reward = []

        # Dense rewards
        points_reward = r.observed_points_reward(
            chief=self.chief, prev_num_inspected=self.prev_num_inspected
        )
        self.reward_components["observed_points"] = points_reward
        reward.append(points_reward)

        delta_v_reward = r.delta_v_reward(
            control=self.deputy.last_control
        )
        self.reward_components["delta_v"] = delta_v_reward
        reward.append(delta_v_reward)

        # Sparse rewards
        success_reward = r.inspection_success_reward(
            chief=self.chief,
            total_points=self.success_threshold,
        )
        self.reward_components["success"] = success_reward
        reward.append(success_reward)

        crash_reward = r.crash_reward(
            chief=self.chief,
            deputy=self.deputy,
            crash_radius=self.crash_radius,
        )
        self.reward_components["crash"] = crash_reward
        reward.append(crash_reward)

        # adding OOB
        scale = 1.0
        max_dist = scale * r.max_distance_reward(
            chief=self.chief,
            deputy=self.deputy,
            max_distance=800,
        )
        self.reward_components["max_dist"] = max_dist
        reward.append(max_dist)

        return reward


class MOWeightedSixDofInspectionEnv(WeightedSixDofInspectionEnv):

    def _get_reward(self):
        reward = []

        # Dense rewards
        points_reward = r.weighted_observed_points_reward(chief=self.chief, prev_weight_inspected=self.prev_weight_inspected)
        self.reward_components["observed_points"] = points_reward
        reward.append(points_reward)

        step_size = 1 / self.simulator.frame_rate
        delta_v_reward = r.delta_v_reward(control=self.deputy.last_control, scale=-0.005, step_size=step_size)
        self.reward_components["delta_v"] = delta_v_reward
        reward.append(delta_v_reward)

        live_timestep_reward = r.live_timestep_reward(t=self.simulator.sim_time, t_max=3000.0)
        self.reward_components["live_timestep"] = live_timestep_reward
        reward.append(live_timestep_reward)

        facing_chief_reward = r.facing_chief_reward(chief=self.chief, deputy=self.deputy, epsilon=0.15)
        self.reward_components["facing_chief"] = facing_chief_reward
        reward.append(facing_chief_reward)

        # Sparse rewards
        success_reward = r.weighted_inspection_success_reward(chief=self.chief, total_weight=self.success_threshold)
        if (success_reward > 0 and closest_fft_distance(chief=self.chief, deputy=self.deputy) < self.crash_radius):
            success_reward = -1.0
        self.reward_components["success"] = success_reward
        reward.append(success_reward)

        crash_reward = r.crash_reward(chief=self.chief, deputy=self.deputy, crash_radius=self.crash_radius)
        self.reward_components["crash"] = crash_reward
        reward.append(crash_reward)

        max_distance_reward = r.max_distance_reward(chief=self.chief, deputy=self.deputy, max_distance=self.max_distance)
        self.reward_components["max_distance"] = max_distance_reward
        reward.append(max_distance_reward)


        # # Velocity Constraint
        # # vel_limit = docking_util.v_limit(self.sim_state, v_max=1, docking_radius=10)
        # vel_limit = 1
        # velocity_constraint_reward = docking_r.velocity_constraint_reward(state=self.sim_state, v_limit=vel_limit)
        # self.reward_components["velocity_limit"] = velocity_constraint_reward
        # reward.append(velocity_constraint_reward)


        # Chief Distance penalty
        rel_dist = docking_util.rel_dist(state=self.sim_state)
        pivot_dist = 200.0
        if rel_dist > pivot_dist:
            chief_distance_reward = docking_r.distance_pivot_reward(state=self.sim_state, prev_state=self.prev_state, pivot=pivot_dist)
        else:
            chief_distance_reward = 0.0
        self.reward_components["distance_penalty"] = chief_distance_reward
        reward.append(chief_distance_reward)

        return reward


class MOWeightedInspectionEnv(WeightedInspectionEnv):
    def _get_reward(self):
        reward = []

        # Dense rewards
        reward.append(r.weighted_observed_points_reward(
            chief=self.chief, weight_inspected=self.prev_weight_inspected
        ))
        reward.append(r.delta_v_reward(v=self.deputy.velocity, prev_v=self.prev_state["deputy"][3:6]))

        # Sparse rewards
        reward.append((
            r.weighted_inspection_success_reward(
                chief=self.chief, total_weight=self.success_threshold
            )
            if closest_fft_distance(chief=self.chief, deputy=self.deputy) < self.crash_radius
            else -1.0
        ))
        reward.append(r.crash_reward(chief=self.chief, deputy=self.deputy, crash_radius=self.crash_radius))

        return np.array(reward)


class MODockingEnv(DockingEnv):
    def _get_reward(self):
        reward = []

        # Dense rewards
        dist_pivot_reward = dr.distance_pivot_reward(
            state=self.sim_state, prev_state=self.prev_state
        )
        self.reward_components["distance_pivot"] = dist_pivot_reward
        reward.append(dist_pivot_reward)

        delta_v_reward = dr.delta_v_reward(
            control=self.deputy.last_control
        )
        self.reward_components["delta_v"] = delta_v_reward
        reward.append(delta_v_reward)

        vel_constraint_reward = dr.velocity_constraint_reward(
            state=self.sim_state, v_limit=v_limit(self.sim_state)
        )
        self.reward_components["velocity_constraint"] = vel_constraint_reward
        reward.append(vel_constraint_reward)

        # Sparse rewards
        success_reward = dr.docking_success_reward(
            state=self.sim_state,
            t=self.simulator.sim_time,
            vel_limit=v_limit(state=self.sim_state),
            docking_radius=self.docking_radius,
            max_time=self.max_time,
        )
        self.reward_components["success"] = success_reward
        reward.append(success_reward)

        timeout_reward = dr.timeout_reward(
            t=self.simulator.sim_time, max_time=self.max_time
        )
        self.reward_components["timeout"] = timeout_reward
        reward.append(timeout_reward)

        crash_reward = dr.crash_reward(
            state=self.sim_state,
            vel_limit=v_limit(state=self.sim_state),
            docking_radius=self.docking_radius,
        )
        self.reward_components["crash"] = crash_reward
        reward.append(crash_reward)

        oob_reward = dr.out_of_bounds_reward(
            state=self.sim_state, max_distance=self.max_distance
        )
        self.reward_components["out_of_bounds"] = oob_reward
        reward.append(oob_reward)

        return reward
