import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from autobs.env.utils_v1 import (
    calc_action_mask,
    calc_upsampling_loc,
    get_stats,
    load_map_normalized,
    resolve_city_map_paths,
    roi_threshold,
    map_size,
)
from autobs.pmnet_adapter import load_pmnet


ACTION_SPACE = [
    {"name": "add_site", "args_schema": {"row": "int", "col": "int", "z_m": "float"}},
    {"name": "move_site", "args_schema": {"id": "int", "row": "int", "col": "int", "z_m": "float"}},
    {"name": "remove_site", "args_schema": {"id": "int"}},
    {"name": "tune_site", "args_schema": {"id": "int", "az": "float", "tilt": "float", "power": "float"}},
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


def sample_candidates(candidates: List[Dict[str, Any]], k: int, seed: int) -> List[Dict[str, Any]]:
    if k <= 0 or k >= len(candidates):
        return candidates
    rng = random.Random(seed)
    return rng.sample(candidates, k)


@dataclass
class Metrics:
    coverage: float
    capacity: float


class ReactEnv:
    def __init__(
        self,
        pixel_map: np.ndarray,
        pmnet,
        goal: Dict[str, Any],
        constraints: Dict[str, Any],
        init_locs: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        self.pixel_map = pixel_map
        self.pmnet = pmnet
        self.goal = goal
        self.constraints = constraints
        self.tx_locs = list(init_locs or [])
        self.last_metrics: Optional[Metrics] = None

    def observe(self) -> Dict[str, Any]:
        return {
            "state": {
                "site_count": len(self.tx_locs),
                "sites": [
                    {"row": int(r), "col": int(c), "z_m": float(height_from_gray(self.pixel_map[r, c]))}
                    for r, c in self.tx_locs
                ],
                "last_metrics": (
                    None
                    if self.last_metrics is None
                    else {"coverage": self.last_metrics.coverage, "capacity": self.last_metrics.capacity}
                ),
            },
            "goal": self.goal,
            "constraints": self.constraints,
        }

    def evaluate(self) -> Metrics:
        _, coverage, capacity = get_stats(self.pixel_map, self.tx_locs, self.pmnet)
        metrics = Metrics(coverage=float(coverage), capacity=float(capacity))
        self.last_metrics = metrics
        return metrics

    def _clamp_loc(self, row: int, col: int) -> Tuple[int, int]:
        row = max(0, min(map_size - 1, row))
        col = max(0, min(map_size - 1, col))
        return row, col

    def step(self, action: Dict[str, Any]) -> Dict[str, Any]:
        name = action.get("name")
        args = action.get("args", {})
        info: Dict[str, Any] = {"ok": True, "error": None}

        if name == "add_site":
            row, col = self._clamp_loc(int(args["row"]), int(args["col"]))
            self.tx_locs.append((row, col))
        elif name == "move_site":
            idx = int(args["id"])
            if idx < 0 or idx >= len(self.tx_locs):
                info.update({"ok": False, "error": "invalid_site_id"})
            else:
                row, col = self._clamp_loc(int(args["row"]), int(args["col"]))
                self.tx_locs[idx] = (row, col)
        elif name == "remove_site":
            idx = int(args["id"])
            if idx < 0 or idx >= len(self.tx_locs):
                info.update({"ok": False, "error": "invalid_site_id"})
            else:
                self.tx_locs.pop(idx)
        elif name == "tune_site":
            # Placeholder: PMNet uses only pixel_map + tx_layer, so tuning does not change metrics.
            pass
        else:
            info.update({"ok": False, "error": "unknown_action"})

        metrics = self.evaluate()
        info["metrics"] = {"coverage": metrics.coverage, "capacity": metrics.capacity}
        return info


def build_decision_payload(
    observation: Dict[str, Any],
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "observation": observation,
        "action_space": ACTION_SPACE,
        "candidates": candidates,
        "selected_action": None,
        "evaluation": {"done": False, "notes": ""},
    }


def is_done(metrics: Metrics, goal: Dict[str, Any], constraints: Dict[str, Any], site_count: int) -> bool:
    target = goal.get("targets", {}).get("coverage_pct")
    if target is not None and metrics.coverage < float(target):
        return False
    site_limit = constraints.get("site_limit")
    if site_limit is not None and site_count > int(site_limit):
        return False
    return True


def plan_action_heuristic(
    env: ReactEnv,
    candidates: List[Dict[str, Any]],
    sample_k: int,
    seed: int,
) -> Dict[str, Any]:
    sampled = sample_candidates(candidates, sample_k, seed)
    best = None
    best_cov = -1.0
    current_locs = list(env.tx_locs)

    for cand in sampled:
        env.tx_locs = current_locs + [(cand["row"], cand["col"])]
        metrics = env.evaluate()
        if metrics.coverage > best_cov:
            best_cov = metrics.coverage
            best = cand

    env.tx_locs = current_locs
    if best is None:
        best = sampled[0] if sampled else {"row": 0, "col": 0, "z_m": 3.0}
    return {"name": "add_site", "args": {"row": best["row"], "col": best["col"], "z_m": best["z_m"]}}


def load_init_locs(path: Optional[str]) -> List[Tuple[int, int]]:
    if not path:
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "locs_opt" in data:
        data = data["locs_opt"]
    return [(int(r), int(c)) for r, c in data]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city_index", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=5)
    parser.add_argument("--candidate_sample", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init_locs_json", default="")
    parser.add_argument("--export_candidates", default="")
    parser.add_argument("--log_path", default="")
    args = parser.parse_args()

    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    env_cfg = config.get("env", {}) if isinstance(config, dict) else {}
    city_map_cfg = env_cfg.get("city_map_path", "")
    city_map_paths = resolve_city_map_paths(
        city_map_path=os.environ.get("CITY_MAP_PATH", city_map_cfg),
        default_path=os.path.join(os.path.dirname(__file__), "../test/dataset/png/buildingsWHeight/0.png"),
    )
    city_map_path = city_map_paths[args.city_index % len(city_map_paths)]
    pixel_map = load_map_normalized(city_map_path)
    pmnet, _ = load_pmnet()

    candidates = build_candidates(pixel_map)
    if args.export_candidates:
        with open(args.export_candidates, "w", encoding="utf-8") as f:
            json.dump(candidates, f, ensure_ascii=False, indent=2)
        print(f"saved candidates: {args.export_candidates}")
        return

    goal = {"primary": "maximize_coverage", "targets": {"coverage_pct": 0.95}}
    constraints = {"site_limit": 20}

    env = ReactEnv(
        pixel_map=pixel_map,
        pmnet=pmnet,
        goal=goal,
        constraints=constraints,
        init_locs=load_init_locs(args.init_locs_json),
    )

    logs: List[Dict[str, Any]] = []
    for step_idx in range(args.max_steps):
        observation = env.observe()
        payload = build_decision_payload(observation, sample_candidates(candidates, args.candidate_sample, args.seed))
        selected_action = plan_action_heuristic(env, candidates, args.candidate_sample, args.seed + step_idx)
        payload["selected_action"] = selected_action

        info = env.step(selected_action)
        metrics = env.last_metrics or Metrics(coverage=0.0, capacity=0.0)
        done = is_done(metrics, goal, constraints, len(env.tx_locs))
        payload["evaluation"] = {"done": done, "notes": info.get("error") or ""}

        logs.append(
            {
                "step": step_idx,
                "payload": payload,
                "metrics": {"coverage": metrics.coverage, "capacity": metrics.capacity},
                "info": info,
            }
        )
        if done:
            break

    if args.log_path:
        with open(args.log_path, "w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)
        print(f"saved log: {args.log_path}")


if __name__ == "__main__":
    main()
