import gymnasium as gym


gym.register(
    id="HCIS-ConveyorPick-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.conveyor_pick_env_cfg:ConveyorPickEnvCfg",
    },
)
