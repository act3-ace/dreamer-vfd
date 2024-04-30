from gymnasium.envs.registration import register

register(
    id="CorlGymnasiumEnv-v0",
    entry_point="dreamer_vfd.envs.corl_gym:CorlInspectionGym",
    max_episode_steps=2000,
)
