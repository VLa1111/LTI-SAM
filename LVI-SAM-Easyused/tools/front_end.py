import cv2
import numpy as np
import matplotlib.pyplot as plt


def uniform_feature_detection(img, grid_size=20, grad_thresh=30):
    # 转为灰度并计算梯度
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy)

    keypoints = []

    h, w = gray.shape
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            y_end = min(y + grid_size, h)
            x_end = min(x + grid_size, w)

            block_mag = mag[y:y_end, x:x_end]
            if block_mag.size == 0:
                continue

            _, max_val, _, max_loc = cv2.minMaxLoc(block_mag)
            if max_val > grad_thresh:
                kp_x = x + max_loc[0]
                kp_y = y + max_loc[1]

                # 检查局部一致性
                l_x1 = max(0, kp_x - 1)
                l_y1 = max(0, kp_y - 1)
                l_x2 = min(w, kp_x + 2)
                l_y2 = min(h, kp_y + 2)
                local_mag = mag[l_y1:l_y2, l_x1:l_x2]
                if local_mag.size > 0 and np.std(local_mag) > 5:
                    keypoints.append((kp_x, kp_y))

    return np.array(keypoints)


def draw_keypoints(img, pts, title):
    img_copy = img.copy()
    for pt in pts:
        cv2.circle(img_copy, (int(pt[0]), int(pt[1])), 2, (0, 255, 0), -1)
    plt.imshow(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")


def main():
    img1 = cv2.imread('/media/jackson/T7/datasets/MS2_syncdata/cloudy_afterrain/thr/img_left_enhanced/000000.png')
    img2 = cv2.imread('/media/jackson/T7/datasets/MS2_syncdata/cloudy_afterrain/rgb/img_left/000000.png')

    if img1 is None or img2 is None:
        print("Could not load one or both images")
        return

    # === 方法1：OpenCV goodFeaturesToTrack ===
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    pts1_opencv = cv2.goodFeaturesToTrack(gray1, maxCorners=200, qualityLevel=0.01, minDistance=10)
    pts2_opencv = cv2.goodFeaturesToTrack(gray2, maxCorners=200, qualityLevel=0.01, minDistance=10)

    # === 方法2：uniformFeatureDetection ===
    pts1_uniform = uniform_feature_detection(img1)
    pts2_uniform = uniform_feature_detection(img2)

    # === 可视化 ===
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    draw_keypoints(img1, pts1_opencv[:, 0] if pts1_opencv is not None else [], "img1 - OpenCV")
    plt.subplot(2, 2, 2)
    draw_keypoints(img1, pts1_uniform, "img1 - Uniform Feature Detection")

    plt.subplot(2, 2, 3)
    draw_keypoints(img2, pts2_opencv[:, 0] if pts2_opencv is not None else [], "img2 - OpenCV")
    plt.subplot(2, 2, 4)
    draw_keypoints(img2, pts2_uniform, "img2 - Uniform Feature Detection")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

