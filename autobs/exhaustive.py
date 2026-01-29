from env.utils_v1 import (
    load_map_normalized,
    calc_optimal_locations,
    _roi_mask,
    roi_threshold,
    roi_is_black,
    coverage_thresholds,
    coverage_weights,
    get_stats,
)
from pmnet_adapter import infer_pmnet
import numpy as np

img = load_map_normalized("/Users/epiphanyer/coding/test/dataset/png/buildingsWHeight/0.png")
roi = _roi_mask(img)
print("roi_is_black:", roi_is_black, "roi_threshold:", roi_threshold, "roi_ratio:", roi.mean())
print("coverage_thresholds:", coverage_thresholds)
locs_opt, cov_opt, cap_opt = calc_optimal_locations(
    img,
    crop_id=0,
    version="single",
    reward_type="coverage",
    pmnet=infer_pmnet,
    use_cache=False,
)
pathgain, cov_dbg, cap_dbg = get_stats(img, locs_opt, pmnet=infer_pmnet)
roi_vals = pathgain[roi]
print("pathgain min/max/mean:", pathgain.min(), pathgain.max(), pathgain.mean())
print("roi pathgain q50/q90:", np.quantile(roi_vals, [0.5, 0.9]))
print("coverage (threshold[-1]):", cov_opt, "capacity:", cap_opt)
print(locs_opt, cov_opt, cap_opt)

# Local refinement search around the best point (±3 pixels)
best_row, best_col = locs_opt[0]
best_score = cov_opt
best_loc = (best_row, best_col)

def _weighted_coverage(pathgain_map, roi_mask):
    total_w = float(coverage_weights.sum())
    if total_w <= 0:
        return 0.0
    acc = 0.0
    for t, w in zip(coverage_thresholds, coverage_weights):
        covered = (pathgain_map >= t) & roi_mask
        acc += float(w) * (covered.sum() / max(1, roi_mask.sum()))
    return acc / total_w

for dr in range(-3, 4):
    for dc in range(-3, 4):
        r = int(best_row + dr)
        c = int(best_col + dc)
        if r < 0 or c < 0 or r >= img.shape[0] or c >= img.shape[1]:
            continue
        pathgain_local, _c, _cap = get_stats(img, [(r, c)], pmnet=infer_pmnet)
        score = _weighted_coverage(pathgain_local, roi)
        if score > best_score:
            best_score = score
            best_loc = (r, c)

print("refined_best:", best_loc, "score:", best_score)
