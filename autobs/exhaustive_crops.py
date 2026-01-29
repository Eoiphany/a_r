import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def _parse_crop_ids(value):
    if value is None or value == "":
        return None
    ids = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        ids.append(int(part))
    return ids or None


def _iter_crops(city_map, crop_size, stride, map_size):
    height, width = city_map.shape
    if height < crop_size or width < crop_size:
        raise ValueError(f"city_map too small for crop_size: {city_map.shape} vs {crop_size}")
    crops_per_row = (width - crop_size) // stride + 1
    crops_per_col = (height - crop_size) // stride + 1
    total_crops = crops_per_row * crops_per_col
    for crop_id in range(total_crops):
        row = crop_id // crops_per_row
        col = crop_id % crops_per_row
        top = row * stride
        left = col * stride
        crop = city_map[top : top + crop_size, left : left + crop_size]
        if crop.shape[0] != crop_size or crop.shape[1] != crop_size:
            continue
        if crop_size != map_size:
            img = Image.fromarray((crop * 255).astype(np.uint8))
            crop = np.asarray(img.resize((map_size, map_size))) / 255.0
        yield crop_id, crop


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city_map_path", required=True)
    parser.add_argument("--version", choices=["single", "multi"], default="single")
    parser.add_argument("--reward_type", choices=["coverage", "capacity"], default="coverage")
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--map_size", type=int, default=256)
    parser.add_argument("--crop_ids", default=None)
    parser.add_argument("--max_crops", type=int, default=None)
    parser.add_argument("--use_cache", action="store_true", default=False)
    parser.add_argument("--save_vis", action="store_true", default=False)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--show_vis", action="store_true", default=False)
    parser.add_argument("--show_nonroi", action="store_true", default=False)
    args = parser.parse_args()

    if args.output_dir:
        os.environ["AUTOBS_OUTPUT_DIR"] = args.output_dir

    from env.utils_v1 import (
        resolve_city_map_paths,
        load_map_normalized,
        # 每次评估都会调用 get_stats，而 get_stats 用 get_powermap 
        # 把 当前 city_map（你的灰度高度图）+ tx_layer 一起输入 PMNet，
        # 所以高度信息已经被包含在每次评分里了。前提是你传入的 city_map 就是含高度的灰度图
        #（你现在用的 buildingsWHeight 正是）。
        calc_optimal_locations,
    )
    from pmnet_adapter import infer_pmnet

    crop_ids = _parse_crop_ids(args.crop_ids)
    map_paths = resolve_city_map_paths(args.city_map_path, args.city_map_path)
    for map_path in map_paths:
        city_map = load_map_normalized(map_path)
        map_name = Path(map_path).stem
        print(f"map: {map_name} shape={city_map.shape}")

        count = 0
        for crop_id, crop in _iter_crops(city_map, args.crop_size, args.stride, args.map_size):
            if crop_ids is not None and crop_id not in crop_ids:
                continue
            locs_opt, cov_opt, cap_opt = calc_optimal_locations(
                crop,
                crop_id=f"{map_name}_{crop_id}",
                version=args.version,
                reward_type=args.reward_type,
                pmnet=infer_pmnet,
                save_vis=args.save_vis,
                use_cache=args.use_cache,
            )
            print(
                f"crop_id={crop_id} locs_opt={locs_opt} "
                f"coverage_opt={float(cov_opt):.6f} capacity_opt={float(cap_opt):.6f}"
            )
            if args.save_vis:
                out_dir = os.environ.get("AUTOBS_OUTPUT_DIR", os.path.join("autobs", "visualize", "output"))
                out_name = f"{args.version}_{map_name}_{crop_id}_exhaustive.png"
                print(f"saved pathgain: {os.path.join(out_dir, out_name)}")
            if args.show_vis:
                from env.utils_v1 import get_stats, _roi_mask
                pathgain, _, _ = get_stats(crop, locs_opt, pmnet=infer_pmnet)
                roi_mask = _roi_mask(crop)
                if args.show_nonroi:
                    roi_mask = ~roi_mask
                # Only visualize ROI; non-ROI is masked out.
                pathgain_vis = np.where(roi_mask, pathgain, np.nan)
                import matplotlib.pyplot as plt
                plt.figure(figsize=(4, 4))
                plt.imshow(pathgain_vis, cmap="viridis", interpolation="nearest")
                plt.title(f"{map_name} crop={crop_id} locs={locs_opt}")
                plt.axis("off")
                plt.show()
            count += 1
            if args.max_crops and count >= args.max_crops:
                break


if __name__ == "__main__":
    main()
#  python autobs/exhaustive_crops.py \
#   --city_map_path /Users/epiphanyer/coding/test/dataset/png/buildingsWHeight/0.png \
#   --crop_size 256 --stride 256 --map_size 256 \
#   --show_vis