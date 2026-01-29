import numpy as np

src = "/Users/epiphanyer/coding/autobs/visualize/sionna/test_scene/france_small.png"
dst = "/Users/epiphanyer/coding/autobs/visualize/sionna/test_scene/france_small_roi.png"

import cv2

img = cv2.imread(src)                     # BGR
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 1) 去掉黑色外边框：找到非黑区域的包围盒
nonborder = gray > 20
ys, xs = np.where(nonborder)
y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()

inner = rgb[y0:y1+1, x0:x1+1]
lab = cv2.cvtColor(inner, cv2.COLOR_RGB2LAB)

L = lab[:, :, 0]   # 亮度
b = lab[:, :, 2]   # b：偏黄(大) ↔ 偏蓝(小)

# 2) 颜色阈值：建筑通常更“蓝/灰”(b更小)，且不会像背景那么亮
#    这两个阈值最需要你按图微调
mask_building = (L < 185) & (b < 131)

# 3) 输出二值：建筑=黑(0)，其他=白(255)
bin_inner = np.where(mask_building, 0, 255).astype(np.uint8)

# 4) 去噪/补洞（可按需要开关）
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
bin_inner = cv2.morphologyEx(bin_inner, cv2.MORPH_OPEN, kernel, iterations=1)   # 去小噪点
bin_inner = cv2.morphologyEx(bin_inner, cv2.MORPH_CLOSE, kernel, iterations=2)  # 补小洞

# 5) 拼回原图尺寸（边框区域设为白）
binary = np.full(gray.shape, 255, dtype=np.uint8)
binary[y0:y1+1, x0:x1+1] = bin_inner

cv2.imwrite(dst, binary)

