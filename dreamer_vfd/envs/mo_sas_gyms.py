"""
This module defines extensions to the safe-autonomy-sims gymnasiums which conform to mo-gymnasium API.
Author: John McCarroll
"""


from safe_autonomy_sims.gym.inspection.inspection_v0 import InspectionEnv
import safe_autonomy_sims.gym.inspection.reward as r
from safe_autonomy_sims.gym.inspection.sixdof_inspection_v0 import WeightedSixDofInspectionEnv
from safe_autonomy_sims.gym.inspection.utils import closest_fft_distance
from safe_autonomy_sims.gym.inspection.weighted_inspection_v0 import WeightedInspectionEnv
from safe_autonomy_sims.gym.docking.docking_v0 import DockingEnv
from safe_autonomy_sims.gym.docking.utils import v_limit
import safe_autonomy_sims.gym.docking.reward as dr
import numpy as np
import safe_autonomy_sims.gym.inspection.utils as utils


class MOInspectionEnv(InspectionEnv):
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
        reward.append(r.observed_points_reward(
            chief=self.chief, num_inspected=self.prev_num_inspected
        ))
        reward.append(r.delta_v_reward(v=self.deputy.velocity, prev_v=self.prev_state["deputy"][3:6]))

        # Sparse rewards
        reward.append(r.inspection_success_reward(
            chief=self.chief,
            total_points=self.success_threshold,
        ))
        reward.append(r.crash_reward(
            chief=self.chief,
            deputy=self.deputy,
            crash_radius=self.crash_radius,
        ))
        return np.array(reward)
    
    def _get_info(self):
        # Get state info
        d = utils.rel_dist(pos1=self.chief.position, pos2=self.deputy.position)

        # Determine if in terminal state
        crash = d < self.crash_radius
        all_inspected = (
            self.chief.inspection_points.get_num_points_inspected()
            >= self.success_threshold
        )

        if crash:
            termination_status = "Crash"
        elif all_inspected:
            termination_status = "Success"
        else:
            termination_status = "None" # maybe Out Of Bounds?

        return {
            'termination_status': termination_status,
        }


class MOWeightedSixDofInspectionEnv(WeightedSixDofInspectionEnv):
    def _get_reward(self):
        reward = []

        # Dense rewards
        reward.append(r.weighted_observed_points_reward(
            chief=self.chief, weight_inspected=self.prev_weight_inspected
        ))
        reward.append(r.delta_v_reward(v=self.deputy.velocity, prev_v=self.prev_state["deputy"][3:6]))

        reward.append(r.live_timestep_reward(t=self.simulator.sim_time, t_max=self.max_time))
        reward.append(r.facing_chief_reward(
            chief=self.chief, deputy=self.deputy, epsilon=0.01
        ))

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
        reward.append(dr.distance_pivot_reward(
            state=self.sim_state, prev_state=self.prev_state
        ))
        reward.append(dr.delta_v_reward(state=self.sim_state, prev_state=self.prev_state))
        reward.append(dr.velocity_constraint_reward(
            state=self.sim_state, v_limit=v_limit(self.sim_state)
        ))

        # Sparse rewards
        reward.append(dr.docking_success_reward(
            state=self.sim_state,
            t=self.simulator.sim_time,
            vel_limit=v_limit(state=self.sim_state),
            docking_radius=self.docking_radius,
            max_time=self.max_time,
        ))
        reward.append(dr.timeout_reward(t=self.simulator.sim_time, max_time=self.max_time))
        reward.append(dr.crash_reward(
            state=self.sim_state,
            vel_limit=v_limit(state=self.sim_state),
            docking_radius=self.docking_radius,
        ))
        reward.append(dr.out_of_bounds_reward(
            state=self.sim_state, max_distance=self.max_distance
        ))
        return np.array(reward)
