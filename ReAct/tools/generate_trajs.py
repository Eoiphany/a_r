import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from autobs.env.utils_v1 import resolve_city_map_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps_dir", default="")
    parser.add_argument("--num_maps", type=int, default=10)
    parser.add_argument("--requests_dir", default="ReAct/requests")
    parser.add_argument("--planner", default="heuristic")
    parser.add_argument("--init_mode", default="ppo")
    parser.add_argument("--ppo_checkpoint", default="checkpoints")
    parser.add_argument("--ppo_version", default="single")
    parser.add_argument("--traj_dir", default="ReAct/trajs")
    parser.add_argument("--max_steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--auto_steps", action="store_true")
    args = parser.parse_args()

    if args.maps_dir:
        maps = resolve_city_map_paths(args.maps_dir, default_path=args.maps_dir)
    else:
        raise ValueError("--maps_dir is required (directory of city maps)")

    maps = maps[: args.num_maps] if args.num_maps > 0 else maps
    req_dir = Path(args.requests_dir)
    requests = sorted(p for p in req_dir.glob("*.txt"))
    if not requests:
        raise FileNotFoundError(f"No request files found in {req_dir}")

    run_script = os.path.join(os.path.dirname(__file__), "..", "run_radiomap.py")
    run_script = os.path.abspath(run_script)

    for map_path in maps:
        for req_path in requests:
            env = os.environ.copy()
            env["CITY_MAP_PATH"] = map_path
            ray_dir = os.path.join("/tmp", "ray_results")
            env.setdefault("RAY_RESULTS_DIR", ray_dir)
            env.setdefault("TUNE_RESULT_DIR", ray_dir)
            env.setdefault("RAY_AIR_LOCAL_CACHE_DIR", ray_dir)
            env.setdefault("RAY_TMPDIR", os.path.join(ray_dir, "tmp"))
            env.setdefault("AUTOBS_DISABLE_OPTIMAL_CACHE", "1")
            cmd = [
                "python",
                run_script,
                "--planner",
                args.planner,
                "--init_mode",
                args.init_mode,
                "--ppo_checkpoint",
                args.ppo_checkpoint,
                "--ppo_version",
                args.ppo_version,
                "--traj_dir",
                args.traj_dir,
                "--user_request_path",
                str(req_path),
                "--city_index",
                "0",
                "--max_steps",
                str(args.max_steps),
                "--seed",
                str(args.seed),
                "--traj_id_mode",
                "map_request",
            ]
            if args.auto_steps:
                cmd.append("--auto_steps")
            print(f"[gen] map={map_path} request={req_path.name}")
            subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
