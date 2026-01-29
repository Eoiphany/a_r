import argparse
import atexit
import json
import os
import re
import shutil
import sys
import urllib.request
import logging
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml
from PIL import Image

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
# Force Ray/RLlib to use a temp dir and clean it to avoid persistent logs.
_ray_results_dir = os.path.join("/tmp", "ray_results")
os.environ.setdefault("RAY_RESULTS_DIR", _ray_results_dir)
os.environ.setdefault("TUNE_RESULT_DIR", _ray_results_dir)
os.environ.setdefault("RAY_AIR_LOCAL_CACHE_DIR", _ray_results_dir)
os.environ.setdefault("RAY_TMPDIR", os.path.join(_ray_results_dir, "tmp"))
os.environ.setdefault("AUTOBS_DISABLE_OPTIMAL_CACHE", "1")

def _cleanup_ray_results() -> None:
    try:
        shutil.rmtree(_ray_results_dir, ignore_errors=True)
    except Exception:
        pass

atexit.register(_cleanup_ray_results)

from wrappers import HistoryWrapper, LoggingWrapper
from radiomap_env import RadioMapEnv, build_candidates, height_from_gray
from autobs.env.utils_v1 import (
    calc_action_mask,
    calc_upsampling_loc,
    load_map_normalized,
    map_size,
    resolve_city_map_paths,
)


def load_prompt(path: str, key: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if key not in data:
        raise KeyError(f"prompt key not found: {key}")
    return data[key]


def format_action(selected_action: Dict[str, Any]) -> str:
    payload = {"selected_action": selected_action}
    return f"DECIDE[{json.dumps(payload, ensure_ascii=True)}]"


def _sites_from_locs(env: RadioMapEnv, locs: List[Tuple[int, int]]) -> List[Dict[str, Any]]:
    sites = []
    for r, c in locs:
        sites.append(
            {
                "row": int(r),
                "col": int(c),
                "z_m": float(height_from_gray(env.pixel_map[r, c])),
            }
        )
    return sites


def plan_action_heuristic(
    env: RadioMapEnv,
    candidates: List[Dict[str, Any]],
    sample_k: int,
    rng: np.random.Generator,
    objective: Dict[str, float],
) -> Dict[str, Any]:
    if not candidates:
        return {"name": "add_site", "args": {"row": 0, "col": 0, "z_m": 3.0}}

    if env.last_metrics is None:
        env._evaluate()
    current_cov = _safe_float(env.last_metrics.coverage if env.last_metrics else 0.0)
    current_cap = _safe_float(env.last_metrics.capacity if env.last_metrics else 0.0)
    target_cov = env.goal.get("targets", {}).get("coverage_pct")
    target_cap = env.goal.get("targets", {}).get("capacity")
    site_limit = env.constraints.get("site_limit")

    if sample_k > 0 and sample_k < len(candidates):
        idx = rng.choice(len(candidates), size=sample_k, replace=False)
        sampled = [candidates[int(i)] for i in idx]
    else:
        sampled = candidates

    current_locs = list(env.tx_locs)

    def score(cov: float, cap: float, site_count: int) -> float:
        return (
            objective.get("w_cov", 1.0) * cov
            + objective.get("w_cap", 0.2) * cap
            - objective.get("w_sites", 0.0) * site_count
        )

    base_score = score(current_cov, current_cap, len(current_locs))

    # --- Add candidate ---
    best_add = None
    best_add_score = -1e9
    best_add_cov = current_cov
    for cand in sampled:
        env.tx_locs = current_locs + [(cand["row"], cand["col"])]
        metrics = env._evaluate()
        cand_cov = _safe_float(metrics.coverage)
        cand_cap = _safe_float(metrics.capacity)
        cand_score = score(cand_cov, cand_cap, len(env.tx_locs))
        if cand_score > best_add_score:
            best_add_score = cand_score
            best_add_cov = cand_cov
            best_add = cand
    env.tx_locs = current_locs
    add_improve = best_add_score - base_score

    # --- Move candidate (limited sampling) ---
    best_move = None
    best_move_score = -1e9
    best_move_cov = current_cov
    move_improve = -1e9
    if current_locs:
        max_sites = min(3, len(current_locs))
        site_idx_sample = rng.choice(len(current_locs), size=max_sites, replace=False)
        eval_moves = (add_improve < 0.01) or (rng.random() < 0.35)
        if eval_moves:
            for site_idx in site_idx_sample:
                for cand in sampled:
                    env.tx_locs = list(current_locs)
                    env.tx_locs[int(site_idx)] = (cand["row"], cand["col"])
                    metrics = env._evaluate()
                    cand_cov = _safe_float(metrics.coverage)
                    cand_cap = _safe_float(metrics.capacity)
                    cand_score = score(cand_cov, cand_cap, len(env.tx_locs))
                    if cand_score > best_move_score:
                        best_move_score = cand_score
                        best_move_cov = cand_cov
                        best_move = (int(site_idx), cand)
            env.tx_locs = current_locs
            move_improve = best_move_score - base_score

    # --- Remove candidate (limited sampling) ---
    best_remove_idx = None
    best_remove_cov = current_cov
    best_remove_score = -1e9
    remove_improve = -1e9
    if len(current_locs) > 1:
        max_sites = min(3, len(current_locs))
        site_idx_sample = rng.choice(len(current_locs), size=max_sites, replace=False)
        eval_remove = (
            (target_cov is not None and current_cov >= float(target_cov))
            or (target_cap is not None and current_cap >= float(target_cap))
            or (rng.random() < 0.2)
        )
        if eval_remove:
            for site_idx in site_idx_sample:
                env.tx_locs = [loc for i, loc in enumerate(current_locs) if i != int(site_idx)]
                metrics = env._evaluate()
                cand_cov = _safe_float(metrics.coverage)
                cand_cap = _safe_float(metrics.capacity)
                cand_score = score(cand_cov, cand_cap, len(env.tx_locs))
                if cand_score > best_remove_score:
                    best_remove_score = cand_score
                    best_remove_cov = cand_cov
                    best_remove_idx = int(site_idx)
            env.tx_locs = current_locs
            remove_improve = best_remove_score - base_score

    # Optional evaluation-only step for richer action distribution.
    if current_locs and rng.random() < 0.12:
        return {
            "name": "Eval",
            "args": {"site_set": _sites_from_locs(env, current_locs), "metric": "score"},
        }

    # --- Decision ---
    # Prefer removal when already meeting target and coverage drop is small.
    if best_remove_idx is not None:
        cov_ok = target_cov is None or current_cov >= float(target_cov)
        cap_ok = target_cap is None or current_cap >= float(target_cap)
        if cov_ok and cap_ok and (current_cov - best_remove_cov) <= 0.005:
            return {
                "name": "Refine",
                "args": {"rule_or_delta": {"op": "remove", "id": best_remove_idx}},
            }

    # If over site limit, remove the least harmful site.
    if site_limit is not None and len(current_locs) >= int(site_limit) and best_remove_idx is not None:
        return {
            "name": "Refine",
            "args": {"rule_or_delta": {"op": "remove", "id": best_remove_idx}},
        }

    # Choose the best improvement among add/move.
    if best_move is not None and move_improve > max(add_improve, remove_improve, 0.0) and move_improve > 0.001:
        site_idx, cand = best_move
        return {
            "name": "Refine",
            "args": {"rule_or_delta": {"op": "move", "id": site_idx, "row": cand["row"], "col": cand["col"]}},
        }

    # Occasionally explore remove for diversity (if not harmful).
    if best_remove_idx is not None and remove_improve > -0.01 and rng.random() < 0.1:
        return {
            "name": "Refine",
            "args": {"rule_or_delta": {"op": "remove", "id": best_remove_idx}},
        }

    # Default to add.
    if best_add is None:
        best_add = sampled[0]

    # If already meeting targets and further improvements are tiny, finish.
    cov_ok = target_cov is None or current_cov >= float(target_cov)
    cap_ok = target_cap is None or current_cap >= float(target_cap)
    if cov_ok and cap_ok and add_improve < 0.001 and move_improve < 0.001:
        metrics = env._evaluate()
        return {
            "name": "Finish",
            "args": {
                "final_site_set": _sites_from_locs(env, current_locs),
                "metrics": {"coverage": float(metrics.coverage), "capacity": float(metrics.capacity)},
            },
        }

    return {
        "name": "Propose",
        "args": {
            "sites": [{"row": best_add["row"], "col": best_add["col"], "z_m": best_add["z_m"]}],
            "mode": "add",
            "note": "heuristic_add",
        },
    }


def plan_action_random(
    env: RadioMapEnv,
    candidates: List[Dict[str, Any]],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    if not candidates:
        return {"name": "Propose", "args": {"sites": [{"row": 0, "col": 0, "z_m": 3.0}], "mode": "add"}}

    if env.last_metrics is None:
        env._evaluate()
    current_cov = _safe_float(env.last_metrics.coverage if env.last_metrics else 0.0)
    current_cap = _safe_float(env.last_metrics.capacity if env.last_metrics else 0.0)
    target_cov = env.goal.get("targets", {}).get("coverage_pct")
    target_cap = env.goal.get("targets", {}).get("capacity")
    site_limit = env.constraints.get("site_limit")
    site_count = len(env.tx_locs)

    cov_ok = target_cov is None or current_cov >= float(target_cov)
    cap_ok = target_cap is None or current_cap >= float(target_cap)
    if cov_ok and cap_ok:
        metrics = env._evaluate()
        return {
            "name": "Finish",
            "args": {
                "final_site_set": _sites_from_locs(env, list(env.tx_locs)),
                "metrics": {"coverage": float(metrics.coverage), "capacity": float(metrics.capacity)},
            },
        }

    actions = []
    if site_count > 0:
        actions.append("Eval")
        actions.append("Move")
    if site_count > 1:
        actions.append("Remove")
    if site_limit is None or site_count < int(site_limit):
        actions.append("Add")
    if not actions:
        actions = ["Add"]

    choice = rng.choice(actions)
    if choice == "Eval":
        return {
            "name": "Eval",
            "args": {"site_set": _sites_from_locs(env, list(env.tx_locs)), "metric": "score"},
        }
    if choice == "Move":
        site_idx = int(rng.integers(0, site_count))
        cand = candidates[int(rng.integers(0, len(candidates)))]
        return {
            "name": "Refine",
            "args": {
                "rule_or_delta": {
                    "op": "move",
                    "id": site_idx,
                    "row": cand["row"],
                    "col": cand["col"],
                }
            },
        }
    if choice == "Remove":
        site_idx = int(rng.integers(0, site_count))
        return {"name": "Refine", "args": {"rule_or_delta": {"op": "remove", "id": site_idx}}}

    cand = candidates[int(rng.integers(0, len(candidates)))]
    return {
        "name": "Propose",
        "args": {"sites": [{"row": cand["row"], "col": cand["col"], "z_m": cand["z_m"]}], "mode": "add"},
    }


def load_init_locs(path: str) -> List[Tuple[int, int]]:
    if not path:
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "locs_opt" in data:
        data = data["locs_opt"]
    return [(int(r), int(c)) for r, c in data]


def _infer_crop_id(city_map_path: str) -> int:
    name = os.path.splitext(os.path.basename(city_map_path))[0]
    digits = re.findall(r"\d+", name)
    return int(digits[-1]) if digits else 0


def load_optimal_cache(
    root_dir: str,
    city_map_path: str,
    version: str,
    reward_type: str,
) -> List[Tuple[int, int]]:
    crop_id = _infer_crop_id(city_map_path)
    data_dir = os.path.join(root_dir, "optimal_locs", f"optimal_{version}_{reward_type}")
    filename = os.path.join(data_dir, f"optimal_{crop_id}.json")
    if not os.path.exists(filename):
        return []
    with open(filename, "r", encoding="utf-8") as f:
        result = json.load(f)
    locs = result.get("locs_opt", [])
    return [(int(r), int(c)) for r, c in locs]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
    except Exception:
        return default
    if np.isnan(num) or np.isinf(num):
        return default
    return num


def infer_request_overrides(user_request: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, float]]:
    text = user_request or ""
    lower = text.lower()
    goal: Dict[str, Any] = {"primary": "maximize_coverage", "targets": {}}
    constraints: Dict[str, Any] = {}
    objective = {"w_cov": 1.0, "w_cap": 0.2, "w_sites": 0.0}

    if ("capacity" in lower) or ("容量" in text):
        goal["primary"] = "maximize_capacity"
        if ("priority" in lower) or ("优先" in text):
            objective["w_cap"] = 1.0
            objective["w_cov"] = 0.3
        else:
            objective["w_cap"] = 0.8
            objective["w_cov"] = 0.4

    if ("coverage" in lower) or ("覆盖" in text):
        if ("capacity" not in lower) and ("容量" not in text):
            goal["primary"] = "maximize_coverage"
            objective["w_cov"] = 1.0
            objective["w_cap"] = 0.2

    if ("min site" in lower) or ("site count" in lower) or ("site limit" in lower) or ("站点" in text):
        objective["w_sites"] = max(objective["w_sites"], 0.02)
    if ("cost" in lower) or ("成本" in text) or ("energy" in lower) or ("能耗" in text):
        objective["w_sites"] = max(objective["w_sites"], 0.05)

    # Prefer explicit target/at-least statements to avoid picking "< 85%" constraints.
    coverage_vals: List[float] = []
    coverage_vals += [
        float(v) / 100.0
        for v in re.findall(
            r"(?:target\s+)?(?:coverage|覆盖).*?(?:>=|>|at least|至少|不低于|不少于)\s*([0-9]+(?:\.[0-9]+)?)\s*%",
            lower,
        )
    ]
    coverage_vals += [
        float(v)
        for v in re.findall(
            r"(?:target\s+)?(?:coverage|覆盖).*?(?:>=|>|at least|至少|不低于|不少于)\s*([01]?\.[0-9]+)",
            lower,
        )
    ]
    if not coverage_vals:
        m = re.search(r"(coverage|覆盖)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*%", lower)
        if m:
            coverage_vals.append(float(m.group(2)) / 100.0)
    if coverage_vals:
        goal["targets"]["coverage_pct"] = max(coverage_vals)

    m = re.search(
        r"(?:target\s+)?(capacity|容量).*?(?:>=|>|at least|至少|不低于|不少于)\s*([0-9]+(?:\.[0-9]+)?)",
        lower,
    )
    if m:
        goal["targets"]["capacity"] = float(m.group(2))

    m = re.search(r"(?:no more than|at most|<=|不超过|上限|最多)\s*([0-9]+)", lower)
    if m and (("site" in lower) or ("站点" in text) or ("cell" in lower)):
        constraints["site_limit"] = int(m.group(1))
    else:
        m = re.search(r"([0-9]+)\s*(?:sites|site|站|小区)", lower)
        if m:
            constraints["site_limit"] = int(m.group(1))

    return goal, constraints, objective


def infer_max_steps(user_request: str, base: int = 5) -> int:
    text = (user_request or "").lower()
    steps = base
    site_limit = None
    m = re.search(r"(?:no more than|at most|<=|上限|最多)\s*([0-9]+)", text)
    if m and (("site" in text) or ("站点" in user_request) or ("cell" in text)):
        site_limit = int(m.group(1))
    else:
        m = re.search(r"([0-9]+)\s*(?:sites|site|站|小区)", text)
        if m:
            site_limit = int(m.group(1))
    if "capacity" in text and "coverage" in text:
        steps += 3
    if any(k in text for k in ["budget", "cost", "energy", "backhaul", "fairness", "公平", "能耗", "成本", "回传"]):
        steps += 2
    if any(k in text for k in ["strict", "严", "必须", "hard", "upper", "上限", "禁"]):
        steps += 1
    if any(k in text for k in ["quick", "快速", "few", "少量", "2 steps", "两步"]):
        steps = max(3, steps - 2)
    if site_limit is not None:
        steps = min(steps, max(3, site_limit + 1))
    return max(3, min(15, steps))


def _resize_map(pixel_map: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    if pixel_map.shape == size:
        return pixel_map
    crop_u8 = (pixel_map * 255).astype(np.uint8)
    unique_vals = np.unique(crop_u8)
    is_binary = len(unique_vals) <= 3 and set(unique_vals.tolist()).issubset({0, 255})
    resample = Image.NEAREST if is_binary else Image.BILINEAR
    img = Image.fromarray(crop_u8)
    img = img.resize(size, resample=resample)
    out = np.asarray(img, dtype=np.float32) / 255.0
    if is_binary:
        out = (out >= 0.5).astype(np.float32)
    return out


def _compute_rllib_action(agent, observation: Dict[str, Any]) -> int:
    try:
        action = agent.compute_single_action(observation)
    except AttributeError:
        try:
            module = agent.get_module()
        except Exception:
            module = agent.get_module("default_policy")
        action_dist_class = module.get_inference_action_dist_cls()
        obs = observation["observations"]
        mask = observation["action_mask"]
        import torch

        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        mask_tensor = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)
        fwd_ins = {"obs": {"observations": obs_tensor, "action_mask": mask_tensor}}
        fwd_out = module.forward_inference(fwd_ins)
        logits = fwd_out["action_dist_inputs"]
        action_dist = action_dist_class.from_logits(logits)
        action = action_dist.sample()[0].detach().cpu().numpy()

    if isinstance(action, tuple):
        action = action[0]
    if isinstance(action, np.ndarray):
        if action.size == 1:
            return int(action.item())
        return int(action[0])
    return int(action)


def init_locs_from_ppo(
    city_map_path: str,
    checkpoint: str,
    version: str = "single",
) -> List[Tuple[int, int]]:
    try:
        from ray.rllib.algorithms.algorithm import Algorithm
    except Exception as exc:
        raise RuntimeError("PPO 初始化需要 ray[rllib] 环境，请先安装依赖。") from exc

    # Reduce noisy Ray/RLlib warnings/logs.
    os.environ.setdefault(
        "PYTHONWARNINGS",
        "ignore::DeprecationWarning,ignore::FutureWarning",
    )
    os.environ.setdefault("RAY_RESULTS_DIR", os.path.join(ROOT_DIR, ".ray_results"))
    os.environ.setdefault("RAY_DISABLE_USAGE_STATS", "1")
    os.environ.setdefault("RAY_DISABLE_LOG_TO_DRIVER", "1")
    os.environ.setdefault("RAY_LOG_TO_STDERR", "0")
    os.environ.setdefault("RAY_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("RAY_LOGGER_LEVEL", "ERROR")
    os.environ.setdefault("RAY_DEDUP_LOGS", "1")
    os.environ.setdefault("RAY_BACKEND_LOG_LEVEL", "error")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    logging.getLogger("ray").setLevel(logging.ERROR)
    logging.getLogger("ray.rllib").setLevel(logging.ERROR)
    logging.getLogger("ray.tune").setLevel(logging.ERROR)

    ckpt = checkpoint
    if ckpt and not os.path.isabs(ckpt):
        ckpt = os.path.join(ROOT_DIR, ckpt)
    autobs_root = os.path.join(ROOT_DIR, "autobs")
    if autobs_root not in sys.path:
        sys.path.insert(0, autobs_root)
    agent = Algorithm.from_checkpoint(os.path.abspath(ckpt))

    pixel_map = load_map_normalized(city_map_path)
    pixel_map = _resize_map(pixel_map, (map_size, map_size))
    mask = calc_action_mask(pixel_map)
    flat = pixel_map.reshape(-1).astype(np.float32)
    if version == "multi":
        obs = np.tile(flat, 2)
    else:
        obs = flat
    observation = {"observations": obs, "action_mask": mask}
    action = _compute_rllib_action(agent, observation)
    row, col = calc_upsampling_loc(int(action))
    return [(int(row), int(col))]


def _openai_api_key(cli_key: str) -> str:
    return cli_key or os.environ.get("OPENAI_API_KEY", "")


def call_openai_chat(
    api_key: str, model: str, messages: List[Dict[str, str]], base_url: str
) -> str:
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required for planner=openai")
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read().decode("utf-8")
    parsed = json.loads(body)
    return parsed["choices"][0]["message"]["content"]


def parse_decide_payload(text: str) -> Dict[str, Any]:
    match = re.search(r"DECIDE\\[(\\{.*\\})\\]", text, flags=re.DOTALL)
    if not match:
        raise ValueError("LLM output missing DECIDE[...] payload")
    return json.loads(match.group(1))


def extract_selected_action(payload: Dict[str, Any]) -> Dict[str, Any]:
    if "selected_action" in payload:
        return payload["selected_action"]
    return payload


def build_openai_messages(prompt_text: str, observation: str) -> List[Dict[str, str]]:
    obs = observation
    if observation.startswith(prompt_text):
        obs = observation[len(prompt_text) :].lstrip("\n")
    return [
        {"role": "system", "content": prompt_text},
        {"role": "user", "content": obs},
    ]


def _sanitize_id(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", text.strip())
    return cleaned.strip("-") or "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city_index", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=5)
    parser.add_argument("--candidate_sample", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init_locs_json", default="")
    parser.add_argument("--log_path", default="")
    parser.add_argument("--prompt_key", default="react_radiomap_0")
    parser.add_argument("--planner", choices=["heuristic", "random", "json", "openai"], default="heuristic")
    parser.add_argument("--llm_json_path", default="")
    parser.add_argument("--openai_api_key", default="")
    parser.add_argument("--openai_model", default="gpt-4o-mini")
    parser.add_argument("--openai_base_url", default="https://api.openai.com")
    parser.add_argument("--user_request", default="")
    parser.add_argument("--user_request_path", default="")
    parser.add_argument(
        "--init_mode",
        choices=["none", "init_json", "optimal_cache", "ppo"],
        default="none",
    )
    parser.add_argument("--optimal_version", default="single")
    parser.add_argument("--optimal_reward_type", default="coverage")
    parser.add_argument("--ppo_checkpoint", default="checkpoints")
    parser.add_argument("--ppo_version", choices=["single", "multi"], default="single")
    parser.add_argument("--traj_dir", default="trajs")
    parser.add_argument("--traj_id", default="")
    parser.add_argument("--traj_id_mode", choices=["map_request", "timestamp"], default="map_request")
    parser.add_argument("--auto_steps", action="store_true")
    args = parser.parse_args()

    env_config_path = os.path.join(os.path.dirname(__file__), "../autobs/config.yaml")
    with open(env_config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    env_cfg = config.get("env", {}) if isinstance(config, dict) else {}
    city_map_cfg = env_cfg.get("city_map_path", "")

    city_map_paths = resolve_city_map_paths(
        city_map_path=os.environ.get("CITY_MAP_PATH", city_map_cfg),
        default_path=os.path.join(os.path.dirname(__file__), "../test/dataset/png/buildingsWHeight/0.png"),
    )
    city_map_path = city_map_paths[args.city_index % len(city_map_paths)]
    print(f"[radiomap] city_map_path={city_map_path}")

    user_request = args.user_request
    if args.user_request_path:
        with open(args.user_request_path, "r", encoding="utf-8") as f:
            user_request = f.read().strip()

    goal = {"primary": "maximize_coverage", "targets": {"coverage_pct": 0.95}}
    constraints = {"site_limit": 20}
    inferred_goal, inferred_constraints, objective = infer_request_overrides(user_request)
    if isinstance(inferred_goal, dict):
        goal["primary"] = inferred_goal.get("primary", goal["primary"])
        goal_targets = inferred_goal.get("targets", {})
        if isinstance(goal_targets, dict):
            goal["targets"].update(goal_targets)
    if isinstance(inferred_constraints, dict):
        constraints.update(inferred_constraints)
    if args.auto_steps:
        args.max_steps = infer_max_steps(user_request, base=args.max_steps)
        print(f"[radiomap] auto max_steps={args.max_steps}")

    init_locs = load_init_locs(args.init_locs_json) if args.init_locs_json else []
    if args.init_mode == "optimal_cache" and not init_locs:
        init_locs = load_optimal_cache(
            ROOT_DIR,
            city_map_path,
            args.optimal_version,
            args.optimal_reward_type,
        )
    if args.init_mode == "ppo" and not init_locs:
        init_locs = init_locs_from_ppo(
            city_map_path=city_map_path,
            checkpoint=args.ppo_checkpoint,
            version=args.ppo_version,
        )
    if args.init_mode == "none":
        init_locs = []

    base_env = RadioMapEnv(
        city_map_path=city_map_path,
        goal=goal,
        constraints=constraints,
        user_request=user_request,
        init_locs=init_locs,
        candidate_sample=args.candidate_sample,
        seed=args.seed,
    )
    prompt_path = os.path.join(os.path.dirname(__file__), "prompts", "radiomap.json")
    prompt_text = load_prompt(prompt_path, args.prompt_key)
    if args.traj_id:
        file_id = _sanitize_id(args.traj_id)
    elif args.traj_id_mode == "map_request":
        map_id = _sanitize_id(os.path.splitext(os.path.basename(city_map_path))[0])
        if args.user_request_path:
            req_id = _sanitize_id(os.path.splitext(os.path.basename(args.user_request_path))[0])
        else:
            req_id = _sanitize_id("inline")
        file_id = f"{map_id}__{req_id}"
    else:
        file_id = None

    env = HistoryWrapper(
        LoggingWrapper(base_env, folder=args.traj_dir, file_id=file_id),
        obs_format="history",
        prompt=prompt_text,
    )

    reset_out = env.reset()
    obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
    candidates = build_candidates(base_env.pixel_map)
    rng = np.random.default_rng(args.seed)
    logs: List[Dict[str, Any]] = []

    for step_idx in range(args.max_steps):
        parsed_request = None
        if args.planner == "heuristic":
            selected_action = plan_action_heuristic(
                base_env,
                candidates,
                args.candidate_sample,
                rng,
                objective,
            )
        elif args.planner == "random":
            selected_action = plan_action_random(base_env, candidates, rng)
        elif args.planner == "json":
            if not args.llm_json_path:
                raise ValueError("--llm_json_path required when planner=json")
            with open(args.llm_json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "parsed_request" in data:
                parsed_request = data["parsed_request"]
            selected_action = extract_selected_action(data)
        else:
            api_key = _openai_api_key(args.openai_api_key)
            messages = build_openai_messages(prompt_text, obs)
            llm_text = call_openai_chat(api_key, args.openai_model, messages, args.openai_base_url)
            payload = parse_decide_payload(llm_text)
            parsed_request = payload.get("parsed_request")
            selected_action = extract_selected_action(payload)

        if isinstance(parsed_request, dict):
            base_env.apply_parsed_request(parsed_request)

        action_str = format_action(selected_action)
        step_out = env.step(action_str)
        if isinstance(step_out, tuple) and len(step_out) == 5:
            obs, reward, terminated, truncated, info = step_out
            done = terminated or truncated
        else:
            obs, reward, done, info = step_out

        logs.append(
            {
                "step": step_idx,
                "action": selected_action,
                "parsed_request": parsed_request,
                "reward": reward,
                "done": done,
                "info": info,
            }
        )

        if done:
            break

    if args.log_path:
        with open(args.log_path, "w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=True, indent=2)
        print(f"saved log: {args.log_path}")

    env.close()


if __name__ == "__main__":
    main()
