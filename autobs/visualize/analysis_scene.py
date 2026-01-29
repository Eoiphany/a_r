import argparse
import json
import os

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _load_array(path):
    if path.lower().endswith(".npy"):
        return np.load(path)
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.float32) / 255.0


def _ensure_2d(arr):
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"expected 2D array, got shape {arr.shape}")
    return arr


def analyze_scene(
    pred,
    roi_mask,
    thresholds=None,
    pred_is_logits=False,
    quantiles=(0.1, 0.3, 0.5, 0.7, 0.9),
    out_dir=".",
    out_name="analysis_scene",
    bins=50,
):
    pred = _ensure_2d(pred).astype(np.float32)
    roi_mask = _ensure_2d(roi_mask).astype(bool)
    if pred.shape != roi_mask.shape:
        raise ValueError(f"pred/roi shape mismatch: {pred.shape} vs {roi_mask.shape}")

    if pred_is_logits:
        pred = _sigmoid(pred)

    if not np.isfinite(pred).all():
        raise ValueError("pred contains NaN/Inf; please clean input.")

    roi_vals = pred[roi_mask]
    if roi_vals.size == 0:
        raise ValueError("ROI mask 为空/无有效像素")

    stats = {
        "N": int(roi_vals.size),
        "min": float(roi_vals.min()),
        "max": float(roi_vals.max()),
        "mean": float(roi_vals.mean()),
        "std": float(roi_vals.std()),
    }
    q_vals = np.quantile(roi_vals, quantiles).astype(float)
    q_map = {f"q{int(q * 100)}": float(v) for q, v in zip(quantiles, q_vals)}

    if thresholds is None:
        thresholds = [q_map["q30"], q_map["q50"], q_map["q70"]]

    thresholds = [float(t) for t in thresholds]
    coverage = []
    for t in thresholds:
        cov = float((roi_vals > t).mean())
        coverage.append(cov)

    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(2, max(2, len(thresholds)), figsize=(4 * max(2, len(thresholds)), 6))

    # Histogram
    ax_hist = axes[0, 0]
    ax_hist.hist(roi_vals, bins=bins, color="#4c72b0", alpha=0.8)
    for t, cov in zip(thresholds, coverage):
        ax_hist.axvline(t, color="#c44e52", linestyle="--", linewidth=1.5, label=f"t={t:.3f}, cov={cov:.3f}")
    ax_hist.set_title("ROI Histogram")
    ax_hist.set_xlabel("pred (ROI)")
    ax_hist.set_ylabel("count")
    ax_hist.legend(fontsize=8)

    # Coverage visualizations
    for i, (t, cov) in enumerate(zip(thresholds, coverage)):
        ax = axes[1, i] if axes.shape[0] > 1 else axes[i]
        ax.imshow(pred, cmap="gray", vmin=0.0, vmax=1.0)
        mask = (pred > t) & roi_mask
        ax.imshow(mask.astype(float), cmap="autumn", alpha=0.4)
        ax.set_title(f"t={t:.3f}, cov={cov:.3f}")
        ax.axis("off")

    # Hide unused axes
    if len(thresholds) < axes.shape[1]:
        for j in range(len(thresholds), axes.shape[1]):
            axes[1, j].axis("off")
    if axes.shape[1] > 1:
        for j in range(1, axes.shape[1]):
            axes[0, j].axis("off")

    fig.tight_layout()
    fig_path = os.path.join(out_dir, f"{out_name}.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    result = {
        "stats": stats,
        "quantiles": q_map,
        "thresholds": thresholds,
        "coverage": coverage,
    }
    json_path = os.path.join(out_dir, f"{out_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("ROI N:", stats["N"])
    print("min/max/mean/std:", stats["min"], stats["max"], stats["mean"], stats["std"])
    print("quantiles:", q_map)
    print("threshold  coverage")
    for t, cov in zip(thresholds, coverage):
        print(f"{t:.6f}  {cov:.6f}")
    print("saved:", fig_path)
    print("saved:", json_path)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_path", default=None)
    parser.add_argument("--roi_path", default=None)
    parser.add_argument("--pred_is_logits", action="store_true")
    parser.add_argument("--thresholds", default=None, help="comma-separated list, e.g. 0.3,0.5,0.7")
    parser.add_argument("--out_dir", default=".")
    parser.add_argument("--out_name", default="analysis_scene")
    args = parser.parse_args()

    if not args.pred_path or not args.roi_path:
        raise SystemExit("pred_path and roi_path are required")

    pred = _load_array(args.pred_path)
    roi = _load_array(args.roi_path)
    thresholds = None
    if args.thresholds:
        thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]

    analyze_scene(
        pred,
        roi,
        thresholds=thresholds,
        pred_is_logits=args.pred_is_logits,
        out_dir=args.out_dir,
        out_name=args.out_name,
    )


if __name__ == "__main__":
    main()
