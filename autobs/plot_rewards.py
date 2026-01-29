# import argparse
# import ast
# import json
# import os

# import matplotlib.pyplot as plt


# def load_history(path):
#     iters = []
#     rewards = []
#     with open(path, "r", encoding="utf-8") as f:
#         for line in f:
#             line = line.strip()
#             if not line:
#                 continue
#             try:
#                 row = json.loads(line)
#             except json.JSONDecodeError:
#                 try:
#                     row = ast.literal_eval(line)
#                 except (ValueError, SyntaxError):
#                     continue
#             iters.append(int(row.get("iter", len(iters) + 1)))
#             reward = row.get("reward_mean", 0.0)
#             rewards.append(float(reward) if reward is not None else 0.0)
#     if not iters:
#         return iters, rewards
#     # Keep only the last contiguous run if iter resets.
#     segments = []
#     start = 0
#     for i in range(1, len(iters)):
#         if iters[i] <= iters[i - 1]:
#             segments.append((start, i))
#             start = i
#     segments.append((start, len(iters)))
#     last_start, last_end = segments[-1]
#     return iters[last_start:last_end], rewards[last_start:last_end]

# # python autobs/plot_rewards.py   --metrics_path /Users/epiphanyer/coding/autobs/reward_history.jsonl --out_path /Users/epiphanyer/coding/autobs/visualize/output/reward_curve.png
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--metrics_path", default="reward_history.jsonl")
#     parser.add_argument("--out_path", default=None)
#     args = parser.parse_args()

#     if not os.path.exists(args.metrics_path):
#         raise FileNotFoundError(f"metrics_path not found: {args.metrics_path}")

#     iters, rewards = load_history(args.metrics_path)
#     if not iters:
#         raise ValueError("No reward history found.")

#     plt.figure(figsize=(6, 4))
#     plt.plot(iters, rewards, marker="o", linewidth=1.5)
#     plt.title("Reward Mean vs Iteration")
#     plt.xlabel("iteration")
#     plt.ylabel("reward_mean")
#     plt.grid(True, alpha=0.3)
#     plt.tight_layout()

#     if args.out_path:
#         plt.savefig(args.out_path, dpi=200)
#         print(f"saved: {args.out_path}")
#     else:
#         plt.show()


# if __name__ == "__main__":
#     main()


import argparse
import ast
import json
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


def load_history(path):
    iters = []
    rewards = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                try:
                    row = ast.literal_eval(line)
                except (ValueError, SyntaxError):
                    continue
            iters.append(int(row.get("iter", len(iters) + 1)))
            reward = row.get("reward_mean", 0.0)
            rewards.append(float(reward) if reward is not None else 0.0)

    if not iters:
        return iters, rewards

    # Keep only the last contiguous run if iter resets.
    segments = []
    start = 0
    for i in range(1, len(iters)):
        if iters[i] <= iters[i - 1]:
            segments.append((start, i))
            start = i
    segments.append((start, len(iters)))
    last_start, last_end = segments[-1]
    return iters[last_start:last_end], rewards[last_start:last_end]


def rolling_mean(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return y.copy()
    window = min(window, len(y))
    kernel = np.ones(window, dtype=float) / window
    # same-length convolution (pad edges)
    y_pad = np.pad(y, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(y_pad, kernel, mode="valid")


def ema(y: np.ndarray, alpha: float) -> np.ndarray:
    # alpha in (0,1], larger -> less smoothing
    alpha = float(alpha)
    if not (0 < alpha <= 1):
        raise ValueError("ema_alpha must be in (0, 1].")
    out = np.empty_like(y, dtype=float)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * y[i] + (1 - alpha) * out[i - 1]
    return out


def downsample(x: np.ndarray, y: np.ndarray, max_points: int):
    if max_points is None or max_points <= 0 or len(x) <= max_points:
        return x, y
    idx = np.linspace(0, len(x) - 1, max_points).round().astype(int)
    idx = np.unique(idx)
    return x[idx], y[idx]


def apply_paper_style(font_family="DejaVu Sans"):
    # 科研/论文常见：干净、克制、易读
    mpl.rcParams.update({
        "font.family": font_family,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.linewidth": 1.0,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "figure.dpi": 100,
        "savefig.bbox": "tight",
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_path", default="reward_history.jsonl")
    parser.add_argument("--out_path", default=None)

    # 美观与科研化选项
    parser.add_argument("--title", default="Reward Mean vs Iteration")
    parser.add_argument("--xlabel", default="Iteration")
    parser.add_argument("--ylabel", default="Reward (mean)")
    parser.add_argument("--fig_w", type=float, default=7.0)   # 更适合报告/论文
    parser.add_argument("--fig_h", type=float, default=4.0)
    parser.add_argument("--dpi", type=int, default=300)

    parser.add_argument("--show_raw", action="store_true",
                        help="Plot raw curve in light alpha for reference.")
    parser.add_argument("--max_points", type=int, default=500,
                        help="Downsample points for plotting if too many. Set <=0 to disable.")
    parser.add_argument("--marker_every", type=int, default=25,
                        help="Draw marker every N points (only on smoothed curve).")
    parser.add_argument("--marker_size", type=float, default=3.0)

    parser.add_argument("--smooth", choices=["none", "rolling", "ema"], default="rolling")
    parser.add_argument("--window", type=int, default=15, help="Rolling window size.")
    parser.add_argument("--ema_alpha", type=float, default=0.12, help="EMA alpha in (0,1].")

    parser.add_argument("--annotate", action="store_true",
                        help="Annotate final and best reward.")
    args = parser.parse_args()

    if not os.path.exists(args.metrics_path):
        raise FileNotFoundError(f"metrics_path not found: {args.metrics_path}")

    iters, rewards = load_history(args.metrics_path)
    if not iters:
        raise ValueError("No reward history found.")

    apply_paper_style()

    x = np.asarray(iters, dtype=float)
    y = np.asarray(rewards, dtype=float)

    # 下采样（避免点太密/marker看起来很“粗糙”）
    x_plot, y_plot = downsample(x, y, args.max_points)

    # 平滑
    if args.smooth == "none":
        y_smooth = y_plot
        smooth_label = "Reward"
    elif args.smooth == "rolling":
        y_smooth = rolling_mean(y_plot, args.window)
        smooth_label = f"Rolling mean (w={min(args.window, len(y_plot))})"
    else:
        y_smooth = ema(y_plot, args.ema_alpha)
        smooth_label = f"EMA (α={args.ema_alpha:g})"

    fig = plt.figure(figsize=(args.fig_w, args.fig_h), constrained_layout=True)
    ax = fig.add_subplot(111)

    # 原始曲线：轻、细、透明（可选）
    if args.show_raw and len(x_plot) >= 2:
        ax.plot(
            x_plot, y_plot,
            linewidth=1.0,
            alpha=0.25,
            label="Raw"
        )

    # 平滑曲线：主视觉（marker 稀疏显示）
    ax.plot(
        x_plot, y_smooth,
        linewidth=2.2,
        marker="o",
        markersize=args.marker_size,
        markevery=max(1, args.marker_every),
        label=smooth_label
    )

    # 轴标签与标题
    ax.set_title(args.title)
    ax.set_xlabel(args.xlabel)
    ax.set_ylabel(args.ylabel)

    # 网格：主网格淡一些 + 次网格更淡（科研常用）
    ax.grid(True, which="major", alpha=0.25)
    ax.minorticks_on()
    ax.grid(True, which="minor", alpha=0.12)

    # 去掉上/右边框（更清爽）
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 标注：最终点 + 最佳点
    if args.annotate and len(x_plot) > 0:
        best_idx = int(np.nanargmax(y_smooth))
        last_idx = len(x_plot) - 1

        ax.scatter([x_plot[best_idx]], [y_smooth[best_idx]], zorder=3)
        ax.annotate(
            f"Best: {y_smooth[best_idx]:.4f}",
            (x_plot[best_idx], y_smooth[best_idx]),
            textcoords="offset points",
            xytext=(8, 8),
            ha="left",
        )

        # ax.scatter([x_plot[last_idx]], [y_smooth[last_idx]], zorder=3)
        # ax.annotate(
        #     f"Final: {y_smooth[last_idx]:.4f}",
        #     (x_plot[last_idx], y_smooth[last_idx]),
        #     textcoords="offset points",
        #     xytext=(8, -14),
        #     ha="left",
        # )

    ax.legend(frameon=False, loc="best")

    if args.out_path:
        fig.savefig(args.out_path, dpi=args.dpi)
        print(f"saved: {args.out_path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()