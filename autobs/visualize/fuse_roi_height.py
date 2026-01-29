import argparse

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roi_path", required=True)
    parser.add_argument("--height_path", required=True)
    parser.add_argument("--out_path", required=True)
    parser.add_argument("--roi_from_height", action="store_true")
    parser.add_argument("--invert_roi", action="store_true")
    parser.add_argument("--roi_threshold", type=float, default=0.5)
    args = parser.parse_args()
    # python autobs/visualize/fuse_roi_height.py \
#   --roi_path /Users/epiphanyer/coding/autobs/visualize/sionna/test_scene/france_small_roi.png \
#   --height_path /Users/epiphanyer/coding/autobs/visualize/sionna/test_scene/france_small_height.png \
#   --out_path /Users/epiphanyer/coding/autobs/visualize/sionna/test_scene/france_small_fused.png \
#   --roi_from_height

    height_img = Image.open(args.height_path).convert("L")
    roi_img = Image.open(args.roi_path).convert("L")

    if roi_img.size != height_img.size:
        # 对齐到 ROI 尺寸：ROI 用最近邻，高度用双线性
        height_img = height_img.resize(roi_img.size, resample=Image.BILINEAR)

    height = np.array(height_img, dtype=np.float32) / 255.0
    roi = np.array(roi_img, dtype=np.float32) / 255.0

    if args.roi_from_height:
        # 直接从高度图生成 ROI，保证投影一致
        roi_mask = (height > 0.0).astype(np.float32)
    else:
        roi_mask = (roi >= args.roi_threshold).astype(np.float32)

    if args.invert_roi:
        roi_mask = 1.0 - roi_mask

    fused = height * roi_mask
    Image.fromarray((fused * 255).astype(np.uint8)).save(args.out_path)
    print(f"saved: {args.out_path}")


if __name__ == "__main__":
    main()
