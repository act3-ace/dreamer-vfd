from gymnasium.envs.registration import register

register(
    id="CorlGymnasiumEnv-v0",
    entry_point="dreamer_vfd.envs.corl_gym:CorlInspectionGym",
    max_episode_steps=2000,
)

register(
    id="MOInspection-v0",
    entry_point="dreamer_vfd.envs.mo_sas_gyms:MOInspectionEnv",
)

register(
    id="MOWeightedSixDofInspection-v0",
    entry_point="dreamer_vfd.envs.mo_sas_gyms:MOWeightedSixDofInspectionEnv",
)

register(
    id="MOWeightedInspection-v0",
    entry_point="dreamer_vfd.envs.mo_sas_gyms:MOWeightedInspectionEnv",
)

register(
    id="MODocking-v0",
    entry_point="dreamer_vfd.envs.mo_sas_gyms:MODockingEnv",
)