import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from autobs.env.utils_v1 import (
    calc_action_mask,
    calc_upsampling_loc,
    get_stats,
    load_map_normalized,
    map_size,
    roi_threshold,
)
from autobs.pmnet_adapter import infer_pmnet, load_pmnet


class textSpace(gym.spaces.Space):
    def contains(self, x) -> bool:
        return isinstance(x, str)


ACTION_SPACE = [
    {
        "name": "Propose",
        "args_schema": {
            "sites": "list[{row:int,col:int,z_m:float}]",
            "mode": "add|replace",
            "note": "str",
        },
    },
    {
        "name": "Eval",
        "args_schema": {
            "site_set": "list[{row:int,col:int,z_m:float}]",
            "metric": "coverage|capacity|score",
        },
    },
    {
        "name": "Refine",
        "args_schema": {
            "rule_or_delta": "dict",
        },
    },
    {
        "name": "Finish",
        "args_schema": {
            "final_site_set": "list[{row:int,col:int,z_m:float}]",
            "metrics": "dict",
        },
    },
    # Backward compatibility
    {"name": "add_site", "args_schema": {"row": "int", "col": "int", "z_m": "float"}},
    {"name": "move_site", "args_schema": {"id": "int", "row": "int", "col": "int", "z_m": "float"}},
    {"name": "remove_site", "args_schema": {"id": "int"}},
]


def height_from_gray(gray: float) -> float:
    if gray <= roi_threshold:
        return 3.0
    return 6.6 + gray * (19.8 - 6.6) + 3.0


def build_candidates(pixel_map: np.ndarray) -> List[Dict[str, Any]]:
    action_mask = calc_action_mask(pixel_map)
    action_ids = np.where(action_mask > 0.5)[0]
    candidates: List[Dict[str, Any]] = []
    for aid in action_ids:
        row, col = calc_upsampling_loc(int(aid))
        gray = float(pixel_map[row, col])
        z_m = float(height_from_gray(gray))
        candidates.append(
            {
                "action_id": int(aid),
                "row": int(row),
                "col": int(col),
                "gray": gray,
                "z_m": z_m,
            }
        )
    return candidates


def sample_candidates(
    candidates: List[Dict[str, Any]],
    k: int,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    if k <= 0 or k >= len(candidates):
        return candidates
    idx = rng.choice(len(candidates), size=k, replace=False)
    return [candidates[int(i)] for i in idx]


@dataclass
class Metrics:
    coverage: float
    capacity: float


class RadioMapEnv(gym.Env):
    def __init__(
        self,
        city_map_path: str,
        goal: Dict[str, Any],
        constraints: Dict[str, Any],
        user_request: str = "",
        init_locs: Optional[List[Tuple[int, int]]] = None,
        pmnet=None,
        candidate_sample: int = 64,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.pixel_map = load_map_normalized(city_map_path)
        if pmnet is None:
            # Warm up cache for infer_pmnet
            load_pmnet()
            self.pmnet = infer_pmnet
        else:
            self.pmnet = pmnet
        self.goal = goal
        self.constraints = constraints
        self.user_request = user_request
        self.parsed_request: Optional[Dict[str, Any]] = None
        self.tx_locs = list(init_locs or [])
        self.last_metrics: Optional[Metrics] = None
        self.last_eval: Optional[Metrics] = None
        self.steps = 0
        self.candidates = build_candidates(self.pixel_map)
        self.candidate_sample = candidate_sample
        self.rng = np.random.default_rng(seed)
        self.observation_space = self.action_space = textSpace()

    def _clamp_loc(self, row: int, col: int) -> Tuple[int, int]:
        row = max(0, min(map_size - 1, row))
        col = max(0, min(map_size - 1, col))
        return row, col

    def _evaluate(self) -> Metrics:
        _, coverage, capacity = get_stats(self.pixel_map, self.tx_locs, self.pmnet)
        metrics = Metrics(coverage=float(coverage), capacity=float(capacity))
        self.last_metrics = metrics
        return metrics

    def _payload(self) -> Dict[str, Any]:
        sample = sample_candidates(self.candidates, self.candidate_sample, self.rng)
        payload = {
            "state": {
                "site_count": len(self.tx_locs),
                "sites": [
                    {
                        "row": int(r),
                        "col": int(c),
                        "z_m": float(height_from_gray(self.pixel_map[r, c])),
                    }
                    for r, c in self.tx_locs
                ],
                "last_metrics": (
                    None
                    if self.last_metrics is None
                    else {
                        "coverage": self.last_metrics.coverage,
                        "capacity": self.last_metrics.capacity,
                    }
                ),
            },
            "user_request": self.user_request,
            "goal": self.goal,
            "constraints": self.constraints,
            "action_space": ACTION_SPACE,
            "candidates": sample,
            "step": self.steps,
        }
        if self.last_eval is not None:
            payload["last_eval"] = {
                "coverage": self.last_eval.coverage,
                "capacity": self.last_eval.capacity,
            }
        if self.parsed_request is not None:
            payload["parsed_request"] = self.parsed_request
        return payload

    def reset(self, seed=None, return_info=False, options=None, idx=None):
        self.steps = 0
        self._evaluate()
        obs = json.dumps(self._payload(), ensure_ascii=True)
        info = {"steps": self.steps, "answer": None}
        return obs, info

    def _parse_action(self, action: str) -> Dict[str, Any]:
        action = action.strip()
        if action.startswith("DECIDE[") and action.endswith("]"):
            action = action[len("DECIDE[") : -1]
        data = json.loads(action)
        if "selected_action" in data:
            return data["selected_action"]
        return data

    def _is_done(self, metrics: Metrics) -> bool:
        target = self.goal.get("targets", {}).get("coverage_pct")
        if target is not None and metrics.coverage < float(target):
            return False
        cap_target = self.goal.get("targets", {}).get("capacity")
        if cap_target is not None and metrics.capacity < float(cap_target):
            return False
        site_limit = self.constraints.get("site_limit")
        if site_limit is not None and len(self.tx_locs) > int(site_limit):
            return False
        return True

    def apply_parsed_request(self, parsed: Dict[str, Any]) -> None:
        self.parsed_request = parsed
        goal = parsed.get("goal")
        if isinstance(goal, dict):
            self.goal = goal
        constraints = parsed.get("constraints")
        if isinstance(constraints, dict):
            self.constraints = constraints

    def step(self, action: str):
        reward = 0.0
        done = False
        info: Dict[str, Any] = {"steps": self.steps}

        try:
            selected = self._parse_action(action)
        except Exception as exc:
            obs = f"Invalid action: {exc}"
            self.steps += 1
            return obs, reward, True, False, info

        name = selected.get("name")
        args = selected.get("args", {})

        if name == "add_site":
            row, col = self._clamp_loc(int(args["row"]), int(args["col"]))
            self.tx_locs.append((row, col))
        elif name == "move_site":
            idx = int(args["id"])
            if 0 <= idx < len(self.tx_locs):
                row, col = self._clamp_loc(int(args["row"]), int(args["col"]))
                self.tx_locs[idx] = (row, col)
            else:
                info["error"] = "invalid_site_id"
        elif name == "remove_site":
            idx = int(args["id"])
            if 0 <= idx < len(self.tx_locs):
                self.tx_locs.pop(idx)
            else:
                info["error"] = "invalid_site_id"
        elif name == "Propose":
            sites = args.get("sites") or args.get("site_set") or []
            mode = args.get("mode", "add")
            if sites:
                proposed = []
                for s in sites:
                    r = int(s.get("row", 0))
                    c = int(s.get("col", 0))
                    r, c = self._clamp_loc(r, c)
                    proposed.append((r, c))
                if mode == "replace":
                    self.tx_locs = proposed
                else:
                    self.tx_locs.extend(proposed)
            else:
                info["error"] = "empty_proposal"
        elif name == "Eval":
            sites = args.get("site_set")
            if sites:
                eval_locs = []
                for s in sites:
                    r = int(s.get("row", 0))
                    c = int(s.get("col", 0))
                    r, c = self._clamp_loc(r, c)
                    eval_locs.append((r, c))
            else:
                eval_locs = list(self.tx_locs)
            _, cov, cap = get_stats(self.pixel_map, eval_locs, self.pmnet)
            self.last_eval = Metrics(coverage=float(cov), capacity=float(cap))
            info["eval_metrics"] = {
                "coverage": self.last_eval.coverage,
                "capacity": self.last_eval.capacity,
            }
        elif name == "Refine":
            delta = args.get("rule_or_delta") or {}
            op = delta.get("op")
            if op == "move":
                idx = int(delta.get("id", -1))
                if 0 <= idx < len(self.tx_locs):
                    row, col = self._clamp_loc(int(delta["row"]), int(delta["col"]))
                    self.tx_locs[idx] = (row, col)
            elif op == "remove":
                idx = int(delta.get("id", -1))
                if 0 <= idx < len(self.tx_locs):
                    self.tx_locs.pop(idx)
            elif op == "add":
                row, col = self._clamp_loc(int(delta["row"]), int(delta["col"]))
                self.tx_locs.append((row, col))
        elif name == "Finish":
            sites = args.get("final_site_set")
            if sites:
                final_locs = []
                for s in sites:
                    r = int(s.get("row", 0))
                    c = int(s.get("col", 0))
                    r, c = self._clamp_loc(r, c)
                    final_locs.append((r, c))
                self.tx_locs = final_locs
            metrics = self._evaluate()
            reward = metrics.coverage
            done = True
            obs = json.dumps(self._payload(), ensure_ascii=True)
            self.steps += 1
            return obs, reward, True, False, info
        else:
            info["error"] = "unknown_action"

        metrics = self._evaluate()
        reward = metrics.coverage
        done = self._is_done(metrics)
        obs = json.dumps(self._payload(), ensure_ascii=True)
        self.steps += 1
        return obs, reward, done, False, info
