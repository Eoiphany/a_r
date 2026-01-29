import argparse
import os

import matplotlib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors


from env.utils_v1 import (
    load_map_normalized,
    _roi_mask,
    get_stats,
    calc_optimal_locations,
)
from pmnet_adapter import infer_pmnet


def safe_quantile(x: np.ndarray, q: float, fallback: float) -> float:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return fallback
    return float(np.quantile(x, q))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city_map_path", required=True)

    # 阈值：支持两种模式
    # 1) 手动：--thresholds "0.08,0.13,0.27"
    # 2) 自动：--auto_thresholds "0.5,0.7,0.9"  (表示用 ROI 内分位数生成阈值)
    parser.add_argument("--thresholds", default="0.08,0.13,0.27")
    parser.add_argument("--auto_thresholds", default=None)

    parser.add_argument("--use_optimal", action="store_true")
    parser.add_argument("--tx_row", type=int, default=None)
    parser.add_argument("--tx_col", type=int, default=None)

    parser.add_argument("--out_path", default="autobs/visualize/output/coverage_compare.png")
    parser.add_argument("--crop_id", type=int, default=0)

    # 可视化参数
    parser.add_argument("--bins", type=int, default=60)
    parser.add_argument("--gamma", type=float, default=0.6, help="PowerNorm gamma; smaller => boost low values")
    parser.add_argument("--stretch_q", default="0.02,0.98", help="vmin/vmax quantiles within ROI, e.g. 0.02,0.98")

    # 障碍物（building）显示
    parser.add_argument("--obstacle_thr", type=float, default=0.10,
                        help="city <= obstacle_thr treated as obstacle (unless invert)")
    parser.add_argument("--invert_obstacle", action="store_true",
                        help="invert obstacle definition if your city semantics are opposite")
    parser.add_argument("--obstacle_alpha", type=float, default=0.85)

    args = parser.parse_args()

    city = load_map_normalized(args.city_map_path)
    roi = _roi_mask(city).astype(bool)

    obstacle = (city <= 0.10)  # 先这样，后面如果反了再改
    obstacle = obstacle.astype(bool)

    if roi.sum() == 0:
        raise ValueError("ROI mask is empty (roi.sum() == 0). Check _roi_mask or city input.")

    # ---- 1) 障碍物 mask（可按你的语义调整）----
    obstacle = (city <= args.obstacle_thr)
    if args.invert_obstacle:
        obstacle = ~obstacle
    obstacle = obstacle.astype(bool)

    # ---- 2) 选 TX 点 ----
    if args.use_optimal:
        locs_opt, _cov, _cap = calc_optimal_locations(
            city,
            crop_id=args.crop_id,
            version="single",
            reward_type="coverage",
            pmnet=infer_pmnet,
            use_cache=False,
        )
        tx_locs = locs_opt
    else:
        if args.tx_row is None or args.tx_col is None:
            raise ValueError("Specify --tx_row and --tx_col, or use --use_optimal")
        tx_locs = [(args.tx_row, args.tx_col)]

    # ---- 3) 路径增益 ----
    pathgain, _cov, _cap = get_stats(city, tx_locs, pmnet=infer_pmnet)
    pathgain = np.asarray(pathgain, dtype=np.float32)

    # ---- 4) 阈值：手动 or ROI 内分位数自动生成 ----
    if args.auto_thresholds is not None:
        qs = [float(x.strip()) for x in args.auto_thresholds.split(",") if x.strip()]
        if len(qs) != 3:
            raise ValueError("--auto_thresholds must be 3 values, e.g. 0.5,0.7,0.9")
        roi_vals = pathgain[roi & np.isfinite(pathgain)]
        thresholds = np.quantile(roi_vals, qs).tolist()
    else:
        thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
        if len(thresholds) != 3:
            raise ValueError("--thresholds must be 3 values, e.g. 0.08,0.13,0.27")

    # ---- 5) ROI 内动态范围拉伸 + PowerNorm（关键）----
    stretch_q0, stretch_q1 = [float(x) for x in args.stretch_q.split(",")]
    roi_vals = pathgain[roi & np.isfinite(pathgain)]
    vmin = safe_quantile(roi_vals, stretch_q0, float(np.nanmin(pathgain)))
    vmax = safe_quantile(roi_vals, stretch_q1, float(np.nanmax(pathgain)))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin = float(np.nanmin(pathgain))
        vmax = float(np.nanmax(pathgain) + 1e-6)

    norm = matplotlib.colors.PowerNorm(gamma=args.gamma, vmin=vmin, vmax=vmax)

    # ---- 6) 只显示 ROI 内的 pathgain；ROI 外设为 NaN 变暗 ----
    pg_show = pathgain.copy()
    pg_show[~roi] = np.nan  # ROI 外变 "bad"
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color=(0.05, 0.05, 0.05, 1.0))  # ROI 外深灰

    import matplotlib.colors as colors

    # 1) 只用 ROI 内的数值来拉伸显示范围（关键：不再固定 0~1）
    roi_vals = pathgain[roi & np.isfinite(pathgain)]
    if roi_vals.size == 0:
        raise ValueError("ROI mask is empty, cannot visualize.")

    vmin = float(np.quantile(roi_vals, 0.005))
    vmax = float(np.quantile(roi_vals, 0.995))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    # 2) 让低值细节更明显（γ 越小越亮）
    norm = colors.PowerNorm(gamma=0.45, vmin=vmin, vmax=vmax)

    # 3) ROI 外区域变黑（更聚焦）
    pg_show = pathgain.astype(np.float32).copy()
    pg_show[~roi] = np.nan

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color=(0.08, 0.08, 0.08, 1.0))  # ROI 外深灰/黑

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), constrained_layout=True)

    im_for_cbar = None
    for ax, t in zip(axes, thresholds):
        # ✅ 注意：先不要把 obstacle 参与 coverage（否则你很容易全变 0）
        covered = (pathgain >= t) & roi
        coverage = covered.sum() / max(1, roi.sum())

        # 底图
        im = ax.imshow(pg_show, cmap=cmap, norm=norm, interpolation="nearest")
        im_for_cbar = im

        # 障碍物仅用于显示（灰色遮罩，不参与 coverage）
        obs_overlay = np.zeros_like(pathgain, dtype=np.float32)
        obs_overlay[obstacle & roi] = 1.0
        ax.imshow(obs_overlay, cmap="gray", alpha=0.55, interpolation="nearest")

        # 覆盖区域：红色叠加 + 红边界
        cov_overlay = np.zeros_like(pathgain, dtype=np.float32)
        cov_overlay[covered] = 1.0
        ax.imshow(cov_overlay, cmap="Reds", alpha=0.45, interpolation="nearest")
        ax.contour(covered.astype(np.uint8), levels=[0.5], colors="red", linewidths=1.0, alpha=0.95)

        # ROI 边界：白线
        ax.contour(roi.astype(np.uint8), levels=[0.5], colors="white", linewidths=0.7, alpha=0.95)

        ax.set_title(f"t={t:.3f}, cov={coverage:.3f}\n(vmin={vmin:.3f}, vmax={vmax:.3f}, γ=0.45)")
        ax.axis("off")

        # 标 TX 点（如果只有一个）
        if len(tx_locs) == 1:
            r, c = tx_locs[0]
            ax.scatter([c], [r], s=35, marker="x", linewidths=2.0)

    # 共享 colorbar
    cbar = fig.colorbar(im_for_cbar, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("Pathgain (normalized)", rotation=90)

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    fig.savefig(args.out_path, dpi=300)
    plt.close(fig)
    print("saved:", args.out_path)
    print("thresholds:", [round(x, 6) for x in thresholds])


if __name__ == "__main__":
    main()
