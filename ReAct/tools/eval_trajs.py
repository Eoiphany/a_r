#!/usr/bin/env python3
import argparse
import json
import math
import os
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Tuple


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except Exception:
        return default


def _iter_traj_files(traj_dir: str) -> Iterable[str]:
    for name in sorted(os.listdir(traj_dir)):
        if not name.endswith(".json"):
            continue
        yield os.path.join(traj_dir, name)


def _parse_action_name(action_str: str) -> str:
    if not action_str or "DECIDE[" not in action_str:
        return "unknown"
    try:
        payload = action_str[action_str.find("DECIDE[") + 7 :].rstrip("]")
        data = json.loads(payload)
        return data.get("selected_action", {}).get("name", "unknown")
    except Exception:
        return "unknown"


def _request_id_from_path(path: str) -> str:
    base = os.path.splitext(os.path.basename(path))[0]
    if "__" in base:
        return base.split("__", 1)[1]
    return "unknown"


def _goal_constraints_ok(last_obs: Dict[str, Any]) -> bool:
    goal = last_obs.get("goal", {}) or {}
    constraints = last_obs.get("constraints", {}) or {}
    state = last_obs.get("state", {}) or {}
    metrics = state.get("last_metrics", {}) or {}

    cov = _safe_float(metrics.get("coverage"), default=0.0)
    cap = _safe_float(metrics.get("capacity"), default=0.0)
    site_count = int(state.get("site_count") or 0)

    targets = goal.get("targets", {}) or {}
    cov_t = targets.get("coverage_pct")
    cap_t = targets.get("capacity")
    site_limit = constraints.get("site_limit")

    if cov_t is not None and cov < float(cov_t):
        return False
    if cap_t is not None and cap < float(cap_t):
        return False
    if site_limit is not None and site_count > int(site_limit):
        return False
    return True


def _summarize_traj(path: str) -> Tuple[Dict[str, Any], Counter]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        return {}, Counter()
    item = data[0]
    actions = item.get("actions", []) or []
    last_obs = {}
    if item.get("observations"):
        try:
            last_obs = json.loads(item["observations"][-1])
        except Exception:
            last_obs = {}
    state = last_obs.get("state", {}) or {}
    metrics = state.get("last_metrics", {}) or {}

    summary = {
        "path": path,
        "request_id": _request_id_from_path(path),
        "steps": int(item.get("steps") or (len(actions) - 1 if actions else 0)),
        "coverage": _safe_float(metrics.get("coverage"), default=0.0),
        "capacity": _safe_float(metrics.get("capacity"), default=0.0),
        "sites": int(state.get("site_count") or 0),
        "ok": _goal_constraints_ok(last_obs),
    }

    action_counts = Counter(_parse_action_name(a) for a in actions)
    return summary, action_counts


def _avg(values: List[float]) -> float:
    return sum(values) / max(len(values), 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj_dirs", nargs="+", required=True)
    parser.add_argument("--labels", nargs="*")
    parser.add_argument("--by_request", action="store_true")
    args = parser.parse_args()

    labels = args.labels or []
    if labels and len(labels) != len(args.traj_dirs):
        raise SystemExit("--labels length must match --traj_dirs length")
    if not labels:
        labels = [f"set{i}" for i in range(len(args.traj_dirs))]

    rows = []
    per_request = defaultdict(list)
    per_actions = {}

    for label, traj_dir in zip(labels, args.traj_dirs):
        summaries = []
        action_counts = Counter()
        for path in _iter_traj_files(traj_dir):
            summary, counts = _summarize_traj(path)
            if not summary:
                continue
            summaries.append(summary)
            action_counts.update(counts)
            per_request[(label, summary["request_id"])].append(summary)
        per_actions[label] = action_counts
        if summaries:
            rows.append(
                {
                    "label": label,
                    "n": len(summaries),
                    "ok_rate": _avg([1.0 if s["ok"] else 0.0 for s in summaries]),
                    "steps": _avg([s["steps"] for s in summaries]),
                    "coverage": _avg([s["coverage"] for s in summaries]),
                    "capacity": _avg([s["capacity"] for s in summaries]),
                    "sites": _avg([s["sites"] for s in summaries]),
                }
            )

    header = (
        "Label".ljust(12)
        + "N".rjust(6)
        + "OK%".rjust(8)
        + "Steps".rjust(8)
        + "Coverage".rjust(12)
        + "Capacity".rjust(12)
        + "Sites".rjust(8)
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            r["label"].ljust(12)
            + f"{r['n']:6d}"
            + f"{r['ok_rate']*100:8.1f}"
            + f"{r['steps']:8.2f}"
            + f"{r['coverage']:12.4f}"
            + f"{r['capacity']:12.4f}"
            + f"{r['sites']:8.2f}"
        )

    print("\nAction distribution:")
    for label in labels:
        counts = per_actions.get(label, Counter())
        total = sum(counts.values()) or 1
        parts = [f"{k}:{counts[k]}({counts[k]/total:.2f})" for k in sorted(counts)]
        print(f"{label}: " + ", ".join(parts))

    if args.by_request:
        print("\nPer-request summary:")
        req_header = (
            "Label".ljust(12)
            + "Request".ljust(20)
            + "N".rjust(6)
            + "OK%".rjust(8)
            + "Coverage".rjust(12)
            + "Capacity".rjust(12)
            + "Sites".rjust(8)
        )
        print(req_header)
        print("-" * len(req_header))
        for (label, req_id), summaries in sorted(per_request.items()):
            if not summaries:
                continue
            ok_rate = _avg([1.0 if s["ok"] else 0.0 for s in summaries])
            cov = _avg([s["coverage"] for s in summaries])
            cap = _avg([s["capacity"] for s in summaries])
            sites = _avg([s["sites"] for s in summaries])
            print(
                label.ljust(12)
                + req_id.ljust(20)[:20]
                + f"{len(summaries):6d}"
                + f"{ok_rate*100:8.1f}"
                + f"{cov:12.4f}"
                + f"{cap:12.4f}"
                + f"{sites:8.2f}"
            )


if __name__ == "__main__":
    main()
