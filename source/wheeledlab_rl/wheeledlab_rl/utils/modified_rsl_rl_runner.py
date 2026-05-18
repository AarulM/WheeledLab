import warnings
import importlib
import rsl_rl
from rsl_rl import runners
import os

try:
    from tqdm import TqdmExperimentalWarning
    warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)
    from tqdm.rich import tqdm
except ImportError:
    tqdm = None

import time
import torch
from collections import deque


def _resolve_class(class_name: str):
    """Resolve a dotted class path like 'a.b.c.MyClass' into the actual class."""
    if "." in class_name:
        module_path, class_name_short = class_name.rsplit(".", 1)
        module = importlib.import_module(module_path)
        return getattr(module, class_name_short)
    return eval(class_name)


class OnPolicyRunner(runners.OnPolicyRunner):
    """Override for logging purposes"""

    def __init__(self, env, agent_cfg, log_cfg, device="cpu"):
        # Resolve dotted class_name in policy config before rsl_rl tries eval()
        if "policy" in agent_cfg and "class_name" in agent_cfg["policy"]:
            class_name = agent_cfg["policy"]["class_name"]
            resolved = _resolve_class(class_name)
            # rsl_rl will eval() the class_name string, so we inject the class
            # into the globals of the rsl_rl runner module so eval() can find it
            import rsl_rl.runners.on_policy_runner as _rsl_module
            _rsl_module.__dict__[resolved.__name__] = resolved
            # Replace dotted path with just the class name so eval() works
            agent_cfg["policy"]["class_name"] = resolved.__name__

        super().__init__(env, agent_cfg, log_cfg.run_log_dir, device)
        self.no_log = log_cfg.no_log
        self.no_wandb = log_cfg.no_wandb
        self.logger_type = None
        if not self.no_wandb:
            self.logger_type = "wandb"

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if not self.no_log and self.logger_type == "wandb":
            from rsl_rl.utils.wandb_utils import WandbSummaryWriter
            self.writer = WandbSummaryWriter(
                log_dir=self.log_dir, flush_secs=10, cfg=self.cfg
            )
            self.writer.log_config(
                self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg
            )

        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        obs, extras = self.env.get_observations()
        critic_obs = extras["observations"].get("critic", obs)
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        self.train_mode()

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(
            self.env.num_envs, dtype=torch.float, device=self.device
        )
        cur_episode_length = torch.zeros(
            self.env.num_envs, dtype=torch.float, device=self.device
        )

        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in tqdm(range(start_iter, tot_iter)):
            start = time.time()
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    obs, rewards, dones, infos = self.env.step(actions)
                    if actions.isnan().any():
                        raise ValueError("NaN in actions")
                    obs = self.obs_normalizer(obs)
                    if "critic" in infos["observations"]:
                        critic_obs = self.critic_obs_normalizer(
                            infos["observations"]["critic"]
                        )
                    else:
                        critic_obs = obs
                    obs, critic_obs, rewards, dones = (
                        obs.to(self.device),
                        critic_obs.to(self.device),
                        rewards.to(self.device),
                        dones.to(self.device),
                    )
                    self.alg.process_env_step(rewards, dones, infos)

                    if not self.no_log:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(
                            cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist()
                        )
                        lenbuffer.extend(
                            cur_episode_length[new_ids][:, 0].cpu().numpy().tolist()
                        )
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop
                self.alg.compute_returns(critic_obs)

            loss_dict = self.alg.update()
            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            if not self.no_log:
                if not self.no_wandb:
                    self.log(locals())
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, "models", f"model_{it}.pt"))
            ep_infos.clear()