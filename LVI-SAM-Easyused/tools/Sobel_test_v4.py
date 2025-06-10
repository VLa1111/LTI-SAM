#!/usr/bin/env python3

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image, Imu
from cv_bridge import CvBridge
from collections import defaultdict
import math

class ThermalTrackerROS:
    def __init__(self):
        self.bridge = CvBridge()
        self.image_sub = rospy.Subscriber(
            "/thermal_image_mono", 
            Image, 
            self.image_callback,
            queue_size=1,
            buff_size=2**24
        )

        self.imu_sub = rospy.Subscriber(
            "/handsfree/imu",
            Imu,
            self.imu_callback,
            queue_size=1
        )

        self.yaw_rate = 0.0
        self.pitch_rate = 0.0
        self.imu_lowpass_alpha = 0.5   # IMU 数据的低通滤波系数

        # 优化参数
        self.grad_thresh = 30          # 梯度幅值的阈值，用于筛选特征点
        self.orient_thresh = 10        # 特征点方向变化的阈值，用于筛选跟踪点
        # self.min_features = 100
        self.target_features = 150
        self.grid_size = 40            # 图像网格大小，用于均匀分布特征点。
        # self.max_dist = 3.0            # 特征点的最大距离，用于筛选
        self.min_lifetime = 3          # 提高最小生命周期
        self.stable_feature_thresh = 6 # 稳定特征点阈值
        self.max_new_features = 100    # 每帧最大新增特征数
        # self.min_gradient = 30         # 最小梯度阈值

        self.lk_params = dict(
            winSize=(31, 31),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
        )

        self.prev = {
            'gray': None,
            'kps': None,
            'orient': None,
            'frame': None,
            'feature_count': 0,
            'lifetime': None
        }

    def imu_callback(self, msg):
        new_yaw = msg.angular_velocity.z
        new_pitch = msg.angular_velocity.y
        self.yaw_rate = self.imu_lowpass_alpha * self.yaw_rate + (1 - self.imu_lowpass_alpha) * new_yaw
        self.pitch_rate = self.imu_lowpass_alpha * self.pitch_rate + (1 - self.imu_lowpass_alpha) * new_pitch

    def _enhance_thermal_image(self, gray): # 在计算梯度图中使用到了
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        denoised = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)
        return denoised
        # return enhanced

    def _compute_gradient(self, gray): # 使用 Sobel 算子计算图像的梯度幅值（mag）和方向（ang）
        enhanced = self._enhance_thermal_image(gray)
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 1.5)
        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)  
        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        # gx = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)  
        # gy = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        return mag, ang, enhanced
    
    def draw_overlay_info(self, image, title, tracked_pts, new_pts):
        overlay = image.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        color = (255, 255, 255)
        cv2.putText(overlay, f"{title}", (10, 20), font, font_scale, (0, 255, 255), thickness + 1)
        cv2.putText(overlay, f"Tracked: {tracked_pts}", (10, 40), font, font_scale, color, thickness)
        # cv2.putText(overlay, f"New: {new_pts}", (10, 60), font, font_scale, color, thickness)
        return overlay


    def _uniform_feature_detection(self, mag, ang, existing_pts=None): # 1、基于梯度幅值从图像中均匀提取特征点；2、支持基于 IMU 数据的优先区域提取；3、检查局部梯度一致性，过滤噪声点
        h, w = mag.shape
        keypoints = []
        orientations = []

        existing_grid = defaultdict(bool)
        if existing_pts is not None:
            for (x, y) in existing_pts:
                gx = int(x) // self.grid_size
                gy = int(y) // self.grid_size
                existing_grid[(gx, gy)] = True

        for y in range(0, h, self.grid_size):
            for x in range(0, w, self.grid_size):
                gx = x // self.grid_size
                gy = y // self.grid_size
                if existing_grid.get((gx, gy), False):
                    continue

                # priority_region = False

                if existing_pts is not None:
                    priority_region = False
                    if abs(self.yaw_rate) > abs(self.pitch_rate): # 偏航运动主导
                        if self.yaw_rate > 0:
                            priority_region = x < w * 2 // 3
                        elif self.yaw_rate < 0:
                            priority_region = x > w // 3
                    elif abs(self.pitch_rate) > 0.05: # 俯仰运动主导
                        if self.pitch_rate > 0:
                            priority_region = y > h // 3
                        elif self.pitch_rate < 0:
                            priority_region = y < h * 2 // 3
                    if not priority_region:
                        if np.random.rand() > 0.8:
                            continue

                y_end = min(y + self.grid_size, h)
                x_end = min(x + self.grid_size, w)
                block_mag = mag[y:y_end, x:x_end]
                block_ang = ang[y:y_end, x:x_end]

                if block_mag.size == 0:
                    continue

                # current_thresh = self.grad_thresh * (0.7 if priority_region else 1.2)
                # 改进梯度幅值阈值 2025-5-27
                mean_grad = np.mean(mag)
                self.grad_thresh = max(30, mean_grad)
                max_val = np.max(block_mag)
                if max_val > self.grad_thresh:
                # if max_val > current_thresh:
                    pt = np.unravel_index(np.argmax(block_mag), block_mag.shape) # 找到最大值位置
                    kp_y = y + pt[0]
                    kp_x = x + pt[1]
                    # 检查局部一致性
                    local_mag = mag[max(0,kp_y-1):min(kp_y+2,h), max(0,kp_x-1):min(kp_x+2,w)]
                    if np.std(local_mag) < 5:  # 局部梯度变化太小，可能是噪声
                        continue
                    keypoints.append((kp_x, kp_y))
                    orientations.append(block_ang[pt[0], pt[1]])

        return np.array(keypoints, dtype=np.float32), np.array(orientations)

    def image_callback(self, msg):
        try:
            curr_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            mag, ang, enhanced = self._compute_gradient(gray)

            if self.prev['gray'] is None:
                self.prev['kps'], self.prev['orient'] = self._uniform_feature_detection(mag, ang)
                self.prev['gray'] = enhanced.copy()
                self.prev['frame'] = curr_frame.copy() # 可视化
                self.prev['feature_count'] = len(self.prev['kps']) # 可视化
                self.prev['lifetime'] = np.ones(len(self.prev['kps']), dtype=np.int32)
                rospy.loginfo(f"Initialized with {len(self.prev['kps'])} features")
                return

            if len(self.prev['kps']) == 0:
                self.prev['gray'] = None
                return

            # LVI-SAM的光流跟踪
            # 输出参数：p1：当前帧中跟踪到的特征点坐标；st1：跟踪状态；err：跟踪误差（未使用）
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(
                self.prev['gray'], enhanced, self.prev['kps'], None, **self.lk_params)

            # 筛选有效的跟踪点
            valid = (st1.ravel() == 1)
            if not np.any(valid): # 如果没有有效的特征点，重置上一帧数据并返回
                rospy.logwarn("No valid features tracked, resetting...")
                self.prev['gray'] = None
                return
            
            # 根据梯度方向图ang，提取当前帧特征点的方向
            valid_kps = p1[valid] 
            curr_orient = np.zeros(len(valid_kps))
            for i, (x, y) in enumerate(valid_kps):
                y_idx = min(int(round(y)), ang.shape[0] - 1)
                x_idx = min(int(round(x)), ang.shape[1] - 1)
                curr_orient[i] = ang[y_idx, x_idx]

            # 筛选方向一致的特征点
            prev_orient_valid = self.prev['orient'][valid]
            prev_lifetime_valid = self.prev['lifetime'][valid]

            orient_diff = np.abs(curr_orient - prev_orient_valid) # 当前帧和上一帧特征点方向的差异
            orient_diff = np.minimum(orient_diff, 360 - orient_diff)
            # 方向差异阈值（self.orient_thresh）和生命周期（self.min_lifetime），筛选方向一致或生命周期较短的特征点
            orient_mask = (orient_diff < self.orient_thresh) | (prev_lifetime_valid < self.min_lifetime) 

            # 更新筛选后的特征点坐标（final_kps）、方向（final_orient）和生命周期（final_lifetime）
            final_kps = valid_kps[orient_mask]
            prev_kps = self.prev['kps'][valid][orient_mask]
            final_orient = curr_orient[orient_mask]
            final_lifetime = prev_lifetime_valid[orient_mask] + 1

            # 补充新增特征点
            num_to_add = min(self.target_features - len(final_kps), self.max_new_features)
            if num_to_add > 0:
                new_kps, new_orient = self._uniform_feature_detection(mag, ang, existing_pts=final_kps)
                rospy.loginfo(f"Number of keypoints: {len(self.prev['kps'])}")
                if len(new_kps) > num_to_add:
                    indices = np.random.choice(len(new_kps), num_to_add, replace=False) # 注意！如果新增的特征点超过了指定特征点，这里是随机选择部分特征点
                    new_kps = new_kps[indices]
                    new_orient = new_orient[indices]
                if len(new_kps) > 0:
                    final_kps = np.vstack([final_kps, new_kps])
                    prev_kps = np.vstack([prev_kps, new_kps])
                    final_orient = np.concatenate([final_orient, new_orient])
                    final_lifetime = np.concatenate([final_lifetime, np.ones(len(new_kps), dtype=np.int32)])
                rospy.loginfo(f"Added {len(new_kps)} new features, total now: {len(final_kps)}")

            self.prev['gray'] = enhanced.copy()
            self.prev['kps'] = final_kps
            self.prev['orient'] = final_orient
            self.prev['lifetime'] = final_lifetime
            self.prev['feature_count'] = len(final_kps)
            self.prev['frame'] = curr_frame.copy()

            # 改进的可视化
            vis = curr_frame.copy()
            for i, (pt1, pt0) in enumerate(zip(final_kps, prev_kps)):
                pt1_int = tuple(int(v) for v in pt1)
                pt0_int = tuple(int(v) for v in pt0)
                # V1：所有生命周期的点都可视化
                # if final_lifetime[i] >= self.stable_feature_thresh:  # 稳定特征点
                #     color = (0, 255, 0)    # 绿色
                # elif final_lifetime[i] >= self.min_lifetime:  # 初步稳定
                #     color = (0, 255, 255)  # 黄色
                # else:                      # 新特征点
                #     color = (255, 0, 0)    # 蓝色
                # cv2.circle(vis, pt1_int, 2, color, -1)
                # # 只绘制稳定特征点的运动轨迹
                # if final_lifetime[i] >= self.stable_feature_thresh:
                #     cv2.line(vis, pt0_int, pt1_int, (0, 200, 0), 1)
                # V2：只可视化绿色的点（稳定特征点）
                if final_lifetime[i] >= self.stable_feature_thresh:
                    color = (0, 255, 0)  # 绿色
                    cv2.circle(vis, pt1_int, 2, color, -1)
                    cv2.line(vis, pt0_int, pt1_int, (0, 200, 0), 1)

            # ========== 1. 可视化梯度图 ==========
            mag_vis = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8) # 其线性缩放到 0~255 范围，并转为opencv可显示的格式
            mag_vis = cv2.cvtColor(mag_vis, cv2.COLOR_GRAY2BGR)
            # mag_vis = cv2.applyColorMap(mag_vis, cv2.COLORMAP_JET) # OpenCV 内置的伪彩色方案 COLORMAP_JET，色彩映射从蓝（低值）→绿→红（高值）

            # ========== 2. OpenCV GFTT + LK 跟踪可视化 ==========
            if not hasattr(self, 'gftt_prev'):
                self.gftt_prev = gray.copy()
                self.gftt_pts = cv2.goodFeaturesToTrack(self.gftt_prev, maxCorners=150, qualityLevel=0.01, minDistance=20)
                self.gftt_frame = curr_frame.copy()
                gftt_vis = self.gftt_frame.copy()
            else:
                gftt_pts_next, st_gftt, err_gftt = cv2.calcOpticalFlowPyrLK(
                    self.gftt_prev, enhanced, self.gftt_pts, None, **self.lk_params)
                
                gftt_vis = curr_frame.copy()
                if gftt_pts_next is not None and st_gftt is not None:
                    for i, (pt1, pt0) in enumerate(zip(gftt_pts_next, self.gftt_pts)):
                        if st_gftt[i]:
                            pt1 = tuple(np.int32(pt1.ravel()))
                            pt0 = tuple(np.int32(pt0.ravel()))
                            cv2.circle(gftt_vis, pt1, 2, (0, 0, 255), -1)
                            cv2.line(gftt_vis, pt0, pt1, (0, 0, 200), 1)

                self.gftt_prev = enhanced.copy()
                self.gftt_pts = cv2.goodFeaturesToTrack(self.gftt_prev, maxCorners=150, qualityLevel=0.01, minDistance=20)

            num_tracked = len(valid_kps)
            num_new = len(new_kps) if 'new_kps' in locals() else 0
            num_gftt_tracked = int(np.sum(st_gftt)) if 'st_gftt' in locals() else 0

            mag_vis_info = self.draw_overlay_info(
                cv2.resize(mag_vis, vis.shape[1::-1]),
                "Mag",
                tracked_pts=0,
                new_pts=0
            )
            vis_info = self.draw_overlay_info(vis, "Ours", tracked_pts=num_tracked, new_pts=num_new)
            gftt_vis_info = self.draw_overlay_info(gftt_vis, "GFTT Tracker", tracked_pts=num_gftt_tracked, new_pts=0)

            vis_combined = cv2.hconcat([mag_vis_info, vis_info, gftt_vis_info])
            cv2.imshow("Combined Tracker Visualization", vis_combined)
            cv2.waitKey(1)


        except Exception as e:
            rospy.logerr(f"Processing error: {str(e)}")
            import traceback
            rospy.logerr(traceback.format_exc())
            self.prev['gray'] = None

if __name__ == "__main__":
    rospy.init_node("thermal_feature_tracker")
    tracker = ThermalTrackerROS()
    rospy.spin()
    cv2.destroyAllWindows()
