from env.utils_v1 import load_map_normalized, _roi_mask, roi_threshold, roi_is_black
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

city_path = "/Users/epiphanyer/coding/test/dataset/png/buildingsWHeight/0.png"
city = load_map_normalized(city_path)
roi = _roi_mask(city)

print("roi_is_black:", roi_is_black, "roi_threshold:", roi_threshold)
print("roi_ratio:", roi.mean())

plt.figure(figsize=(5,5))
plt.imshow(roi, cmap="gray")
plt.title("ROI Mask")
plt.axis("off")
plt.show()

from env.utils_v1 import get_stats
from autobs.pmnet_adapter import infer_pmnet
import numpy as np

# 随便选一个站点（或用穷举出的 locs_opt）
tx_locs = [(3, 43)]
pathgain, cov, cap = get_stats(city, tx_locs, pmnet=infer_pmnet)

print("pathgain min/max/mean:", pathgain.min(), pathgain.max(), pathgain.mean())
print("coverage:", cov, "capacity:", cap)

roi_vals = pathgain[roi]
print("roi pathgain q50/q90:", np.quantile(roi_vals, [0.5, 0.9]))