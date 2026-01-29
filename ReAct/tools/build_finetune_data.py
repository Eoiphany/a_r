import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def load_prompt(path: str, key: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if key not in data:
        raise KeyError(f"prompt key not found: {key}")
    return data[key]


def clean_nan(text: str) -> str:
    text = re.sub(r"\bNaN\b", "null", text)
    text = re.sub(r"\bInfinity\b", "null", text)
    text = re.sub(r"\b-Infinity\b", "null", text)
    return text


def build_history(
    observations: List[str],
    actions: List[str],
    step_idx: int,
) -> str:
    observation = observations[0] + "\n"
    for i in range(1, step_idx + 1):
        observation += f"Action {i}: {actions[i - 1]}\nObservation {i}: {observations[i]}\n\n"
    return observation


def iter_trajs(traj_dir: Path) -> Iterable[Dict[str, List[str]]]:
    for path in sorted(traj_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and "observations" in item and "actions" in item:
                    yield item


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj_dir", default="trajs")
    parser.add_argument("--prompt_path", default="ReAct/prompts/radiomap.json")
    parser.add_argument("--prompt_key", default="react_radiomap_0")
    parser.add_argument("--output", default="ReAct/train_data/radiomap.jsonl")
    parser.add_argument("--max_trajs", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--no_clean_nan", action="store_true")
    args = parser.parse_args()

    traj_dir = Path(args.traj_dir)
    if not traj_dir.exists():
        raise FileNotFoundError(f"traj_dir not found: {traj_dir}")

    prompt_text = load_prompt(args.prompt_path, args.prompt_key)
    output_path = Path(args.output)
    os.makedirs(output_path.parent, exist_ok=True)

    total = 0
    with output_path.open("w", encoding="utf-8") as f:
        for traj_idx, traj in enumerate(iter_trajs(traj_dir)):
            if args.max_trajs and traj_idx >= args.max_trajs:
                break
            observations = traj.get("observations", [])
            actions = traj.get("actions", [])
            if args.no_clean_nan is False:
                observations = [clean_nan(o) for o in observations]
            steps = min(len(actions), len(observations) - 1)
            if args.max_steps:
                steps = min(steps, args.max_steps)
            for step_idx in range(steps):
                history = build_history(observations, actions, step_idx)
                record = {
                    "messages": [
                        {"role": "system", "content": prompt_text},
                        {"role": "user", "content": history},
                        {"role": "assistant", "content": actions[step_idx]},
                    ]
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                total += 1

    print(f"Wrote {total} samples to {output_path}")


if __name__ == "__main__":
    main()
