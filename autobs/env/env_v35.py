import os
from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from PIL import Image
from gymnasium.core import ActType, ObsType
from gymnasium.spaces import Discrete, Dict, Box

from env.utils_v1 import (
    ROOT_DIR,
    load_map_normalized,
    calc_action_mask,
    calc_upsampling_loc,
    get_powermap,
    get_stats,
    coverage_thresholds,
    resolve_city_map_paths,
)
try:
    from autobs.pmnet_adapter import infer_pmnet
except ModuleNotFoundError:
    from pmnet_adapter import infer_pmnet


class BaseEnvironment(gym.Env):
    """MDP environment of multi-BS, version 3.5."""

    def __init__(self, config: dict) -> None:
        self.version = "v35"
        self.reward_type = config.get("reward_type", "coverage")
        self.map_size = config.get("map_size", 256)
        self.action_space_size = config.get("action_space_size", 32)
        default_map_path = os.path.join(ROOT_DIR, "visualize", "USC_city_map.png")
        self.city_map_path = config.get("city_map_path", default_map_path)
        self.crop_size = config.get("crop_size", 512)
        self.stride = config.get("stride", 100)
        self.n_bs = 2

        self.action_space: Discrete = Discrete(self.action_space_size ** 2)
        self.observation_space: Dict = Dict(
            {
                "observations": Box(
                    low=0.0, high=1.0, shape=(self.map_size ** 2 * 2,), dtype=np.float32
                ),
                "action_mask": Box(low=0.0, high=1.0, shape=(self.action_space.n,), dtype=np.float32),
            }
        )

        self._city_map_paths = resolve_city_map_paths(self.city_map_path, default_map_path)
        self._map_index = -1
        self._current_map_path = None
        self._city_map = None
        self._tx_locs = []
        self._steps = 0
        self._tx_layer = None

    def _advance_city_map(self) -> None:
        if not self._city_map_paths:
            return
        if len(self._city_map_paths) == 1:
            map_path = self._city_map_paths[0]
        else:
            self._map_index = (self._map_index + 1) % len(self._city_map_paths)
            map_path = self._city_map_paths[self._map_index]
        if map_path != self._current_map_path:
            self._city_map = load_map_normalized(map_path)
            self._current_map_path = map_path

    def _sample_crop(self):
        height, width = self._city_map.shape
        crops_per_row = (width - self.crop_size) // self.stride + 1
        total_crops = crops_per_row * ((height - self.crop_size) // self.stride + 1)
        crop_id = np.random.randint(0, total_crops)
        row = crop_id // crops_per_row
        col = crop_id % crops_per_row
        top = row * self.stride
        left = col * self.stride
        crop = self._city_map[top : top + self.crop_size, left : left + self.crop_size]
        if crop.shape[0] != self.map_size or crop.shape[1] != self.map_size:
            img = Image.fromarray((crop * 255).astype(np.uint8))
            crop = np.asarray(img.resize((self.map_size, self.map_size))) / 255.0
        return crop

    def _build_obs(self):
        if self._steps == 0:
            obs = np.tile(self._pixel_map.reshape(-1), 2)
            return obs.astype(np.float32)

        power_map = get_powermap(self._pixel_map, self._tx_layer, pmnet=infer_pmnet)
        coverage_masks = np.array([0.5, 0.75, 1.0])
        next_obs = np.zeros_like(power_map)
        for i in range(len(coverage_thresholds)):
            covered = np.where(power_map >= coverage_thresholds[i], coverage_masks[i], 0)
            next_obs = np.maximum(next_obs, covered)
        obs = np.concatenate((self._pixel_map, next_obs), axis=None)
        return obs.astype(np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObsType, dict[str, Any]]:
        super().reset(seed=seed)
        self._tx_locs = []
        self._steps = 0
        self._tx_layer = None

        self._advance_city_map()
        crop = self._sample_crop()
        self._pixel_map = crop
        obs = np.clip(self._build_obs(), 0.0, 1.0).astype(np.float32)
        mask = calc_action_mask(crop).astype(np.float32)
        return {"observations": obs, "action_mask": mask}, {}

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        row, col = calc_upsampling_loc(action)
        self._tx_locs.append((row, col))
        self._steps += 1

        if self._tx_layer is None:
            self._tx_layer = np.zeros_like(self._pixel_map, dtype=float)
        self._tx_layer[row - 3 : row + 3, col - 3 : col + 3] = 1

        done = self._steps >= self.n_bs
        reward = 0.0
        if done:
            _pathgain, coverage_reward, capacity_reward = get_stats(
                self._pixel_map, self._tx_locs, pmnet=infer_pmnet
            )
            reward = coverage_reward if self.reward_type == "coverage" else capacity_reward

        obs = np.clip(self._build_obs(), 0.0, 1.0).astype(np.float32)
        mask = calc_action_mask(self._pixel_map).astype(np.float32)
        info = {
            "accumulated_reward": reward,
            "n_bs": self.n_bs,
            "steps": self._steps,
        }
        return {"observations": obs, "action_mask": mask}, reward, done, False, info
