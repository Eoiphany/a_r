import yaml
import os

import torch
from ray.rllib.algorithms import PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec

from rl_module.action_mask_rlm import PPOActionMaskRLM
from env.utils_v1 import dict_update, ROOT_DIR
from env.callbacks import AsyncActionCallbacks


def get_ppo_config(BaseEnvironment):
    config= yaml.safe_load(open(os.path.join(ROOT_DIR, f'config.yaml'), 'r'))
    algo_name = 'ppo'
    env_config = dict_update(config.get("env"), {"algo_name": algo_name})
    train_config = config.get("train", {})
    
    ppo_config = (
        PPOConfig()
        .api_stack(enable_rl_module_and_learner=True, enable_env_runner_and_connector_v2=True)
        .environment(env=BaseEnvironment, env_config=env_config, disable_env_checking=True)
        # Keep env sampling responsive for slow inference by using local runner
        # and smaller rollout fragments.
        .env_runners(
            num_env_runners=0,
            rollout_fragment_length=50,
            sample_timeout_s=120,
        )
        .framework("torch")
        .resources(
            num_gpus=torch.cuda.device_count(),
        )
        # exploration() deprecated in new RLlib API; use default env_runners settings.
        .training(
            gamma=train_config.get("gamma", 0.99),
            train_batch_size=train_config.get("train_batch_size", 4000),
            minibatch_size=train_config.get("sgd_minibatch_size", 256),
        )
        .callbacks(AsyncActionCallbacks)
        # experimental() flags removed in newer RLlib versions.
    )
    if not config["env"].get("no_masking", True):
        ppo_config = ppo_config.rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=PPOActionMaskRLM,
                model_config=config["train"].get("model", {}),
            ),
        )
    agent_config = ppo_config
    agent = agent_config.build()
    return agent
