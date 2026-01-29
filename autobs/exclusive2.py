import numpy as np

def score_multi_threshold(pathgain, roi, thresholds, weights=None):
    """
    score = sum_i w_i * coverage(t_i)
    coverage(t) = mean( pathgain >= t ) over ROI
    """
    if weights is None:
        weights = [1.0] * len(thresholds)
    if len(weights) != len(thresholds):
        raise ValueError("weights length must match thresholds length")

    weights = np.asarray(weights, dtype=np.float32)
    weights = weights / (weights.sum() + 1e-12)

    roi_cnt = max(1, int(roi.sum()))
    s = 0.0
    covs = []
    for t, w in zip(thresholds, weights):
        cov = float(((pathgain >= t) & roi).sum() / roi_cnt)
        covs.append(cov)
        s += float(w) * cov
    return s, covs


def find_best_tx_multi_threshold(city, roi, obstacle, thresholds, weights=None,
                                 step=8, topk=30, refine_step=2, pmnet=infer_pmnet):
    """
    在 valid=ROI&~obstacle 的候选点里，最大化 多阈值加权 coverage score
    用：粗网格搜索 -> topk 周围精搜
    """
    H, W = city.shape
    valid = roi & (~obstacle)

    coords = np.argwhere(valid)
    if coords.size == 0:
        raise ValueError("No valid candidate points (roi&~obstacle is empty).")

    # 粗采样
    coords_coarse = coords[(coords[:, 0] % step == 0) & (coords[:, 1] % step == 0)]
    if coords_coarse.size == 0:
        coords_coarse = coords  # 兜底：不采样

    scored = []
    for r, c in coords_coarse:
        r, c = int(r), int(c)
        pathgain, _, _ = get_stats(city, [(r, c)], pmnet=pmnet)
        pathgain = np.asarray(pathgain, dtype=np.float32)

        score, covs = score_multi_threshold(pathgain, roi, thresholds, weights)
        scored.append((score, covs, r, c))

    scored.sort(reverse=True, key=lambda x: x[0])
    best_coarse = scored[0]
    top = scored[:topk]

    # 精搜：围绕 topk 的点做局部搜索
    best = best_coarse
    for score0, covs0, r0, c0 in top:
        rmin, rmax = max(0, r0 - step), min(H - 1, r0 + step)
        cmin, cmax = max(0, c0 - step), min(W - 1, c0 + step)

        for r in range(rmin, rmax + 1, refine_step):
            for c in range(cmin, cmax + 1, refine_step):
                if not valid[r, c]:
                    continue
                pathgain, _, _ = get_stats(city, [(r, c)], pmnet=pmnet)
                pathgain = np.asarray(pathgain, dtype=np.float32)

                score, covs = score_multi_threshold(pathgain, roi, thresholds, weights)
                if score > best[0]:
                    best = (score, covs, r, c)

    return {
        "best_score": best[0],
        "best_covs": best[1],      # 对应每个阈值的 coverage
        "tx_row": best[2],
        "tx_col": best[3],
        "best_coarse": best_coarse,
    }



if __name__ == "__main__":
    parser.add_argument("--weights", default=None,
                    help='weights for thresholds, e.g. "0.2,0.3,0.5" (must match thresholds count)')
    parser.add_argument("--auto_tx", action="store_true",
                        help="auto select tx by multi-threshold weighted score (grid search)")
    parser.add_argument("--search_step", type=int, default=8)
    parser.add_argument("--search_topk", type=int, default=30)
    parser.add_argument("--refine_step", type=int, default=2)
    
    # thresholds 已经解析好了：len=3
    if args.weights is not None:
        weights = [float(x.strip()) for x in args.weights.split(",") if x.strip()]
        if len(weights) != len(thresholds):
            raise ValueError("--weights length must match thresholds length")
    else:
        weights = None  # 默认均匀

    # obstacle（你之前已经加过）如果没有，就加：
    # obstacle = (city <= 0.10).astype(bool)

    if args.auto_tx:
        res = find_best_tx_multi_threshold(
            city=city,
            roi=roi,
            obstacle=obstacle,
            thresholds=thresholds,
            weights=weights,
            step=args.search_step,
            topk=args.search_topk,
            refine_step=args.refine_step,
            pmnet=infer_pmnet,
        )
        tx_locs = [(res["tx_row"], res["tx_col"])]
        print("AUTO_TX selected:", tx_locs[0],
            "best_score=", round(res["best_score"], 6),
            "covs(per threshold)=", [round(x, 4) for x in res["best_covs"]])

    elif args.use_optimal:
        # 你原来的 optimal（如果你想保留就留）
        locs_opt, _cov, _cap = calc_optimal_locations(
            city, crop_id=args.crop_id, version="single",
            reward_type="coverage", pmnet=infer_pmnet, use_cache=False
        )
        tx_locs = locs_opt

    else:
        if args.tx_row is None or args.tx_col is None:
            raise ValueError("Specify --tx_row and --tx_col, or use --auto_tx / --use_optimal")
        tx_locs = [(args.tx_row, args.tx_col)]

