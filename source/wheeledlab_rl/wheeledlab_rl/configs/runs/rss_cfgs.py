from isaaclab.utils import configclass

from wheeledlab_rl.configs import (
    EnvSetup, RslRlRunConfig, RLTrainConfig, AgentSetup, LogConfig
)

@configclass
class RSS_DRIFT_CONFIG(RslRlRunConfig):
    env_setup = EnvSetup(
        num_envs=1024,
        task_name="Isaac-MushrDriftRL-v0"
    )
    train = RLTrainConfig(
        num_iterations=5000,
        rl_algo_lib="rsl",
        rl_algo_class="ppo",
        log=LogConfig(
            video_interval=15000
        ),
    )
    agent_setup = AgentSetup(
        entry_point="rsl_rl_cfg_entry_point"
    )

@configclass
class RSS_VISUAL_CONFIG(RslRlRunConfig):
    env_setup = EnvSetup(
        num_envs=512,
        task_name="Isaac-MushrVisualRL-v0"
    )
    train = RLTrainConfig(
        num_iterations=300,
        rl_algo_lib="rsl",
        rl_algo_class="ppo"
    )
    agent_setup = AgentSetup(
        entry_point="rsl_rl_cfg_entry_point"
    )

@configclass
class RSS_ELEV_CONFIG(RslRlRunConfig):
    env_setup = EnvSetup(
        num_envs=1024,
        task_name="Isaac-MushrElevationRL-v0"
    )
    train = RLTrainConfig(
        num_iterations=5000,
        rl_algo_lib="rsl",
        rl_algo_class="ppo"
    )
    agent_setup = AgentSetup(
        entry_point="rsl_rl_cfg_entry_point"
    )

######################################
##### CURRICULUM LEARNING STAGES #####
######################################

# Stage 1 — Easy track, NO termination (warmup), no randomization
# This is what's currently running. Defined here for clarity / future re-runs.
@configclass
class RSS_VISUAL_STAGE1(RslRlRunConfig):
    env_setup = EnvSetup(
        num_envs=512,
        task_name="Isaac-MushrVisualEasy-v0"
    )
    train = RLTrainConfig(
        num_iterations=300,
        rl_algo_lib="rsl",
        rl_algo_class="ppo"
    )
    agent_setup = AgentSetup(
        entry_point="rsl_rl_cfg_entry_point"
    )


# Stage 2 — Easy track, termination ON, no randomization
# Loads checkpoint from Stage 1.
# IMPORTANT: set load_run to the Stage 1 run name before launching!
@configclass
class RSS_VISUAL_STAGE2(RslRlRunConfig):
    env_setup = EnvSetup(
        num_envs=512,
        task_name="Isaac-MushrVisualEasy-v0"
    )
    train = RLTrainConfig(
        num_iterations=600,
        rl_algo_lib="rsl",
        rl_algo_class="ppo",
        load_run=None,  # SET TO STAGE 1 RUN NAME (e.g., "stellar-frog-42")
        load_run_checkpoint=0,  # 0 means load latest
        set_env_step=20000,  # Force past warmup (300 iters * 64 steps = 19200, round up)
    )
    agent_setup = AgentSetup(
        entry_point="rsl_rl_cfg_entry_point"
    )


# Stage 3 — Medium track, termination ON, no randomization
@configclass
class RSS_VISUAL_STAGE3(RslRlRunConfig):
    env_setup = EnvSetup(
        num_envs=512,
        task_name="Isaac-MushrVisualMedium-v0"
    )
    train = RLTrainConfig(
        num_iterations=600,
        rl_algo_lib="rsl",
        rl_algo_class="ppo",
        load_run=None,  # SET TO STAGE 2 RUN NAME
        load_run_checkpoint=0,
        set_env_step=20000,
    )
    agent_setup = AgentSetup(
        entry_point="rsl_rl_cfg_entry_point"
    )


# Stage 4 — Hard track, termination ON, no randomization
@configclass
class RSS_VISUAL_STAGE4(RslRlRunConfig):
    env_setup = EnvSetup(
        num_envs=512,
        task_name="Isaac-MushrVisualHard-v0"
    )
    train = RLTrainConfig(
        num_iterations=600,
        rl_algo_lib="rsl",
        rl_algo_class="ppo",
        load_run=None,  # SET TO STAGE 3 RUN NAME
        load_run_checkpoint=0,
        set_env_step=20000,
    )
    agent_setup = AgentSetup(
        entry_point="rsl_rl_cfg_entry_point"
    )


# Stage 5 — Hard track + full domain randomization
@configclass
class RSS_VISUAL_STAGE5(RslRlRunConfig):
    env_setup = EnvSetup(
        num_envs=512,
        task_name="Isaac-MushrVisualHardRandom-v0"
    )
    train = RLTrainConfig(
        num_iterations=600,
        rl_algo_lib="rsl",
        rl_algo_class="ppo",
        load_run=None,  # SET TO STAGE 4 RUN NAME
        load_run_checkpoint=0,
        set_env_step=20000,
    )
    agent_setup = AgentSetup(
        entry_point="rsl_rl_cfg_entry_point"
    )
