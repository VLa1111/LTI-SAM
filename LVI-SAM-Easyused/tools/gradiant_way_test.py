import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. 读取图像（灰度）
img = cv2.imread("/media/jackson/T7/datasets/M2DGR/extracted_frames/frame_00000.png", cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("图像未找到，请确认路径正确")

# 2. 计算 Sobel 梯度
grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

# 3. 计算 magnitude（强度图）和方向
magnitude = np.sqrt(grad_x**2 + grad_y**2)
direction = np.arctan2(grad_y, grad_x)

# 4. 梯度图归一化到 0-255 显示范围
magnitude_display = np.uint8(255 * (magnitude / magnitude.max()))

# 5. 可视化图像准备（原图 + 梯度箭头）
step = 15
scale = 5

# 创建 RGB 图像用于画箭头
vis_img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

for y in range(0, img.shape[0], step):
    for x in range(0, img.shape[1], step):
        gx = grad_x[y, x]
        gy = grad_y[y, x]
        mag = magnitude[y, x]
        if mag > 30:  # 只显示强梯度区域
            # 正方向 ∇I：蓝色箭头
            pt1 = (x, y)
            pt2 = (int(x + gx / scale), int(y + gy / scale))
            cv2.arrowedLine(vis_img, pt1, pt2, color=(255, 255, 0), thickness=1, tipLength=0.3)

            # 反方向 -∇I：红色箭头
            pt2_inv = (int(x - gx / scale), int(y - gy / scale))
            cv2.arrowedLine(vis_img, pt1, pt2_inv, color=(0, 0, 255), thickness=1, tipLength=0.3)

# 6. 横向拼接并显示（左：梯度强度图，右：方向可视化图）
combined = np.hstack((cv2.cvtColor(magnitude_display, cv2.COLOR_GRAY2RGB), vis_img))

# 使用 matplotlib 展示
plt.figure(figsize=(16, 8))
plt.imshow(combined[..., ::-1])  # BGR 转 RGB
plt.title("Left: Gradient Magnitude | Right: Gradient Direction (∇I in blue / -∇I in red)")
plt.axis("off")
plt.tight_layout()
plt.show()

