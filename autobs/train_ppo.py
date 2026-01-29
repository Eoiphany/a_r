import argparse
import os

from ray.rllib.algorithms.algorithm import Algorithm

from ppo_config import get_ppo_config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--version", choices=["single", "multi"], default="single")
    parser.add_argument("-r", "--reward_type", choices=["coverage", "capacity"], default="coverage")
    parser.add_argument("--city_map_path", default=None)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--checkpoint_dir", default="./checkpoints")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--metrics_path", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    # python autobs/train_ppo.py -v single -r coverage --iters 30 --checkpoint_dir /Users/epiphanyer/coding/autobs/checkpoints/ 
    args = parse_args()

    if args.version == "single":
        from env.env_v1122 import BaseEnvironment
    else:
        from env.env_v35 import BaseEnvironment

    if args.resume:
        agent = Algorithm.from_checkpoint(os.path.abspath(args.resume))
        agent.config.env_config.update(
            {
                "reward_type": args.reward_type,
            }
        )
    else:
        agent = get_ppo_config(BaseEnvironment)
        agent.config.env_config.update(
            {
                "reward_type": args.reward_type,
            }
        )

    if args.city_map_path:
        agent.config.env_config.update({"city_map_path": args.city_map_path})

    checkpoint_dir = os.path.abspath(args.checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)
    metrics_path = args.metrics_path or os.path.join(checkpoint_dir, "reward_history.jsonl")
    for i in range(args.iters):
        result = agent.train()
        reward_mean = result.get("episode_reward_mean")
        if reward_mean is None:
            reward_mean = result.get("sampler_results", {}).get("episode_reward_mean")
        if reward_mean is None:
            reward_mean = result.get("env_runners", {}).get("episode_return_mean")
        timesteps = result.get("timesteps_total") or result.get("num_env_steps_sampled")
        print(f"iter={i+1} reward_mean={reward_mean} timesteps={timesteps}")
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(
                f'{{"iter": {i+1}, "reward_mean": {reward_mean}, "timesteps": {timesteps}}}\n'
            )
        if (i + 1) % 1 == 0:
            checkpoint = agent.save(checkpoint_dir)
            print(f"iter={i+1} checkpoint={checkpoint}")
