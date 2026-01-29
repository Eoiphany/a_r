import argparse
import json
import os
from glob import glob

import numpy as np
import matplotlib.pyplot as plt

from env.utils_v1 import load_map_normalized, _roi_mask, get_stats
from pmnet_adapter import infer_pmnet


def parse_floats(s: str):
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def compute_pathgain(city, tx_row, tx_col):
    pathgain, _, _ = get_stats(city, [(int(tx_row), int(tx_col))], pmnet=infer_pmnet)
    return np.asarray(pathgain, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city_map_path", required=True,
                        help="single file or glob, e.g. /.../*.png")
    parser.add_argument("--out_dir", default="autobs/visualize/output/dist_summary")

    # 站点选取方式：固定/ROI中心/随机
    parser.add_argument("--tx_mode", default="roi_center", choices=["fixed", "roi_center", "random"])
    parser.add_argument("--tx_row", type=int, default=120)
    parser.add_argument("--tx_col", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)

    # 你想看的分位数阈值（会标在图上）
    parser.add_argument("--quantiles", default="0.3,0.5,0.7,0.9")

    # coverage curve 的阈值扫描范围
    parser.add_argument("--curve_min", type=float, default=0.0)
    parser.add_argument("--curve_max", type=float, default=0.6)
    parser.add_argument("--curve_n", type=int, default=120)

    # 是否保存 json（可选）
    parser.add_argument("--save_json", action="store_true")

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    qs = parse_floats(args.quantiles)
    if len(qs) == 0:
        raise ValueError("--quantiles cannot be empty")

    # 支持 glob
    paths = sorted(glob(args.city_map_path)) if any(ch in args.city_map_path for ch in "*?[]") else [args.city_map_path]
    if not paths:
        raise FileNotFoundError(f"No files matched: {args.city_map_path}")

    rng = np.random.default_rng(args.seed)

    all_roi_vals = []

    for i, p in enumerate(paths):
        city = load_map_normalized(p)
        roi = _roi_mask(city).astype(bool)
        if roi.sum() == 0:
            continue

        # 选择 tx
        if args.tx_mode == "fixed":
            tx = (args.tx_row, args.tx_col)
        elif args.tx_mode == "roi_center":
            rr, cc = np.argwhere(roi).mean(axis=0)
            tx = (int(rr), int(cc))
        else:  # random
            coords = np.argwhere(roi)
            r, c = coords[rng.integers(0, len(coords))]
            tx = (int(r), int(c))

        pathgain = compute_pathgain(city, tx[0], tx[1])
        roi_vals = pathgain[roi & np.isfinite(pathgain)]
        if roi_vals.size == 0:
            continue

        all_roi_vals.append(roi_vals)

    if not all_roi_vals:
        raise ValueError("No valid ROI values collected. Check input path / ROI mask.")

    all_roi_vals = np.concatenate(all_roi_vals)

    # 计算分位数阈值
    q_thresholds = [float(np.quantile(all_roi_vals, q)) for q in qs]

    # coverage 曲线：P(pathgain >= t)
    curve_ts = np.linspace(args.curve_min, args.curve_max, args.curve_n).astype(np.float32)
    curve_cov = [float((all_roi_vals >= t).mean()) for t in curve_ts]

    # ---------------- 图 1：直方图 ----------------
    hist_path = os.path.join(args.out_dir, "hist.png")
    fig = plt.figure(figsize=(10, 5))
    plt.hist(all_roi_vals, bins=60)
    plt.title("ROI pathgain distribution (histogram)")
    plt.xlabel("pathgain value in ROI")
    plt.ylabel("count")

    for q, t in zip(qs, q_thresholds):
        cov = float((all_roi_vals >= t).mean())
        plt.axvline(t, linestyle="--", linewidth=2.0)
        plt.text(t, plt.ylim()[1] * 0.85, f"q={q:.2f}\nt={t:.3f}\ncov={cov:.3f}",
                 rotation=90, va="top")

    plt.tight_layout()
    plt.savefig(hist_path, dpi=200)
    plt.close(fig)

    # ---------------- 图 2：coverage 曲线 ----------------
    curve_path = os.path.join(args.out_dir, "coverage_curve.png")
    fig = plt.figure(figsize=(10, 5))
    plt.plot(curve_ts, curve_cov)
    plt.title("Coverage vs threshold (ROI)")
    plt.xlabel("threshold t")
    plt.ylabel("coverage = P(pathgain >= t)")

    # 标出分位数阈值点
    for q, t in zip(qs, q_thresholds):
        cov = float((all_roi_vals >= t).mean())
        plt.scatter([t], [cov])
        plt.text(t, cov, f"  q={q:.2f}", va="center")

    plt.tight_layout()
    plt.savefig(curve_path, dpi=200)
    plt.close(fig)

    print("Saved:")
    print(" -", hist_path)
    print(" -", curve_path)

    # 可选：json 报告（不想要就不加 --save_json）
    if args.save_json:
        report = {
            "n_files": len(paths),
            "n_pixels_total_roi": int(all_roi_vals.size),
            "roi_min": float(all_roi_vals.min()),
            "roi_max": float(all_roi_vals.max()),
            "roi_mean": float(all_roi_vals.mean()),
            "roi_std": float(all_roi_vals.std()),
            "quantiles": qs,
            "quantile_thresholds": q_thresholds,
            "curve": {
                "curve_min": float(args.curve_min),
                "curve_max": float(args.curve_max),
                "curve_n": int(args.curve_n),
            }
        }
        json_path = os.path.join(args.out_dir, "summary.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(" -", json_path)


if __name__ == "__main__":
    main()
