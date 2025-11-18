## 多尺度canny可视化
# import cv2
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.ndimage import gaussian_filter1d
# import os

# def gaussian_derivative_edge(img, sigma):
#     """
#     Compute gradient magnitude using Gaussian derivative in x and y directions
#     """
#     # Apply Gaussian derivative (first order) separately in X and Y
#     Ix = gaussian_filter1d(img, sigma=sigma, order=1, axis=1)
#     Iy = gaussian_filter1d(img, sigma=sigma, order=1, axis=0)

#     # Gradient magnitude
#     grad_mag = np.sqrt(Ix**2 + Iy**2)

#     # Normalize to 0–1
#     grad_mag = (grad_mag - grad_mag.min()) / (grad_mag.max() - grad_mag.min() + 1e-5)

#     # Optional: inverse edge map (for highlighting weak edges)
#     inv_edge = 1.0 / (1.0 + grad_mag)
#     inv_edge = np.clip(inv_edge, 0, 1)

#     return grad_mag, inv_edge

# def visualize_edges(image_path):
#     if not os.path.exists(image_path):
#         print(f"❌ Image not found: {image_path}")
#         return

#     # Load grayscale image
#     img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
#     if img is None:
#         print("❌ Failed to load image.")
#         return

#     sigmas = [1, 3, 5]
#     plt.figure(figsize=(12, 6))

#     for i, sigma in enumerate(sigmas):
#         grad_mag, inv_edge = gaussian_derivative_edge(img, sigma)

#         # Show original gradient magnitude
#         plt.subplot(2, len(sigmas), i + 1)
#         plt.imshow(grad_mag, cmap='gray')
#         plt.title(f"Gradient (σ={sigma})")
#         plt.axis('off')

#         # Show inverse edge map
#         plt.subplot(2, len(sigmas), i + 1 + len(sigmas))
#         plt.imshow(inv_edge, cmap='gray')
#         plt.title(f"Inverse Edge (σ={sigma})")
#         plt.axis('off')

#     plt.suptitle("Gaussian Derivative Edge Maps", fontsize=16)
#     plt.tight_layout()
#     plt.show()

# # ========== 使用示例 ==========
# if __name__ == "__main__":
#     # 替换为你自己的图像路径
#     image_path = "/home/jackson/Tool_Box/save_img/frame_00000.png"
#     visualize_edges(image_path)


#!/usr/bin/env python
import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from collections import defaultdict

# ----------- 参数配置 ------------
MAX_FEATURES = 150
MIN_DIST = 20
HOG_WIN_SIZE = (16, 16)
STABLE_LENGTH = 3  # 至少连续多少帧才认为是稳定追踪
IMG_TOPIC = "/thermal_image_raw"

# ----------- 全局变量 ------------
bridge = CvBridge()
hog = cv2.HOGDescriptor(_winSize=HOG_WIN_SIZE,
                        _blockSize=(16, 16),
                        _blockStride=(8, 8),
                        _cellSize=(8, 8),
                        _nbins=9)

frame_buffer = []       # 存储最近几帧图像
keypoints_buffer = []   # 存储每帧的关键点
descs_buffer = []       # 存储每帧的描述子
ids_buffer = []         # 每帧每个关键点的 ID

track_history = defaultdict(list)
next_feature_id = 0
frame_count = 0

# ----------- 提取特征函数 ------------
def extract_features(img_gray):
    pts = cv2.goodFeaturesToTrack(img_gray, MAX_FEATURES, 0.01, MIN_DIST)
    if pts is None:
        return [], [], []
    pts = np.intp(pts).reshape(-1, 2)

    kps = [cv2.KeyPoint(x=float(x), y=float(y), size=16) for x, y in pts]
    descriptors = []
    valid_kps = []

    for kp in kps:
        patch = cv2.getRectSubPix(img_gray, HOG_WIN_SIZE, kp.pt)
        if patch.shape != HOG_WIN_SIZE:
            continue
        desc = hog.compute(patch)
        if desc is not None:
            descriptors.append(desc.flatten())
            valid_kps.append(kp)

    descriptors = np.array(descriptors)
    pts = np.array([kp.pt for kp in valid_kps], dtype=np.float32)
    return valid_kps, descriptors, pts

# ----------- 匹配函数 ------------
def match_features(desc1, desc2):
    if len(desc1) == 0 or len(desc2) == 0:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    return matcher.match(desc1, desc2)

# ----------- 主回调函数 ------------
def image_callback(msg):
    global next_feature_id, frame_buffer, keypoints_buffer, descs_buffer, ids_buffer, frame_count

    try:
        img = bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
    except Exception as e:
        rospy.logerr(f"cv_bridge error: {e}")
        return

    frame_count += 1
    img_vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    keypoints, descriptors, pts = extract_features(img)
    ids = []

    if len(frame_buffer) == 0:
        # 第一帧：初始化 ID
        ids = list(range(next_feature_id, next_feature_id + len(keypoints)))
        next_feature_id += len(keypoints)
    else:
        # 匹配上一帧
        prev_kps = keypoints_buffer[-1]
        prev_descs = descs_buffer[-1]
        prev_ids = ids_buffer[-1]

        matches = match_features(prev_descs, descriptors)
        matched_prev = set()
        matched_next = set()
        ids = [-1] * len(keypoints)

        for m in matches:
            idx1 = m.queryIdx
            idx2 = m.trainIdx
            ids[idx2] = prev_ids[idx1]
            matched_prev.add(idx1)
            matched_next.add(idx2)

        for i in range(len(keypoints)):
            if ids[i] == -1:
                ids[i] = next_feature_id
                next_feature_id += 1

    # 记录轨迹历史
    for id_, kp in zip(ids, keypoints):
        track_history[id_].append((frame_count, kp.pt))

    # 可视化连续轨迹
    for id_, pt in zip(ids, pts):
        history = track_history[id_]
        color = (0, 255, 0) if len(history) >= STABLE_LENGTH else (0, 0, 255)

        # 连续画线
        for i in range(1, len(history)):
            f0, p0 = history[i-1]
            f1, p1 = history[i]
            if f1 - f0 == 1:
                cv2.line(img_vis, tuple(map(int, p0)), tuple(map(int, p1)), color, 1)

        cv2.circle(img_vis, tuple(map(int, pt)), 2, color, -1)

    cv2.putText(img_vis, f"Frame {frame_count}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow("Tracking", img_vis)
    key = cv2.waitKey(1)
    if key == 27:
        rospy.signal_shutdown("User exit")

    # 更新缓存（最多存 3 帧）
    frame_buffer.append(img)
    keypoints_buffer.append(keypoints)
    descs_buffer.append(descriptors)
    ids_buffer.append(ids)

    if len(frame_buffer) > 3:
        frame_buffer.pop(0)
        keypoints_buffer.pop(0)
        descs_buffer.pop(0)
        ids_buffer.pop(0)

# ----------- 主入口 ------------
if __name__ == "__main__":
    rospy.init_node("thermal_tracker_node")
    rospy.Subscriber(IMG_TOPIC, Image, image_callback, queue_size=1, buff_size=2**24)
    rospy.loginfo("Thermal tracker running. Waiting for image topic...")
    rospy.spin()

