from typing import Mapping, Any

import gymnasium as gym
import torch as th

from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import DefaultPPOTorchRLModule
from ray.rllib.core.rl_module.rl_module import RLModuleConfig
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.utils.typing import TensorStructType
from ray.rllib.utils.torch_utils import FLOAT_MIN


class PPOActionMaskRLM(DefaultPPOTorchRLModule):
    """PPO RL module with action masking

    """
    def __init__(self, config: RLModuleConfig = None, observation_space=None, action_space=None, **kwargs):
        catalog_class = kwargs.pop("catalog_class", None)
        model_cfg = kwargs.get("model_config_dict") or kwargs.get("model_config") or {}
        if config is not None:
            observation_space = config.observation_space
            action_space = config.action_space
            model_cfg = config.model_config_dict or model_cfg
            catalog_class = config.catalog_class or catalog_class
        if isinstance(observation_space, gym.spaces.Dict):
            observation_space = observation_space["observations"]
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            model_config=model_cfg,
            catalog_class=catalog_class,
        )
        self.mask_forward_fn = mask_forward_fn

    def _forward_inference(self, batch: TensorStructType, **kwargs) -> Mapping[str, Any]:
        # print(batch[SampleBatch.OBS].shape)
        return self.mask_forward_fn(super()._forward_inference, batch, **kwargs)

    def _forward_exploration(self, batch: TensorStructType, **kwargs) -> Mapping[str, Any]:
        return self.mask_forward_fn(super()._forward_exploration, batch, **kwargs)

    def _forward_train(self, batch: TensorStructType, **kwargs) -> Mapping[str, Any]:
        return self.mask_forward_fn(super()._forward_train, batch, **kwargs)

    def compute_values(self, batch, **kwargs):
        obs = batch.get(SampleBatch.OBS)
        if isinstance(obs, dict) and "observations" in obs:
            batch = dict(batch)
            batch[SampleBatch.OBS] = obs["observations"]
        return super().compute_values(batch, **kwargs)


def mask_forward_fn(forward_fn, batch, **kwargs):
    """Forward function that masks actions

    Args:
        forward_fn: inference/exploration/train.
        batch: Input experience batch.
        **kwargs:

    Returns:
        The forward function output (logits corresponding to probability distribution of actions) with masking.

    """
    # Extract the available actions tensor from the observation.
    action_mask = batch[SampleBatch.OBS]["action_mask"]

    # Modify the incoming batch so that the default models can compute logits and values as usual.
    batch[SampleBatch.OBS] = batch[SampleBatch.OBS]["observations"]
    outputs = forward_fn(batch, **kwargs)

    # Mask logits
    logits = outputs[SampleBatch.ACTION_DIST_INPUTS]
    # Convert action_mask into a [0.0 || -inf]-type mask.
    inf_mask = th.clamp(th.log(action_mask), min=FLOAT_MIN)
    masked_logits = logits + inf_mask

    # Replace original values with masked values.
    outputs[SampleBatch.ACTION_DIST_INPUTS] = masked_logits

    return outputs
