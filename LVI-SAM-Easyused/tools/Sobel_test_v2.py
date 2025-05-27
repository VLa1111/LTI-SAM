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
            "/thermal_image_raw", 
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
        self.imu_lowpass_alpha = 0.8

        self.grad_thresh = 25
        self.orient_thresh = 20
        self.min_features = 100
        self.target_features = 200
        self.grid_size = 20
        self.max_dist = 3.0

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
            'new_mask': None
        }

    def imu_callback(self, msg):
        # 低通滤波 IMU yaw/pitch 角速度
        new_yaw = msg.angular_velocity.z
        new_pitch = msg.angular_velocity.y
        self.yaw_rate = self.imu_lowpass_alpha * self.yaw_rate + (1 - self.imu_lowpass_alpha) * new_yaw
        self.pitch_rate = self.imu_lowpass_alpha * self.pitch_rate + (1 - self.imu_lowpass_alpha) * new_pitch

    def _enhance_thermal_image(self, gray):
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        denoised = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)
        return denoised

    def _compute_gradient(self, gray):
        enhanced = self._enhance_thermal_image(gray)
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 1.5)
        gx = cv2.Scharr(blurred, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(blurred, cv2.CV_32F, 0, 1)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        return mag, ang, enhanced

    def _uniform_feature_detection(self, mag, ang, existing_pts=None):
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

                # 基于 IMU yaw/pitch 决定补点偏向方向（示例策略）
                if existing_pts is not None:
                    if abs(self.yaw_rate) > abs(self.pitch_rate):
                        if self.yaw_rate > 0 and x < w // 2:  # 右转 ➜ 补左边
                            pass
                        elif self.yaw_rate < 0 and x > w // 2:  # 左转 ➜ 补右边
                            pass
                        else:
                            continue
                    elif abs(self.pitch_rate) > 0.05:
                        if self.pitch_rate > 0 and y > h // 2:  # 抬头 ➜ 补下方
                            pass
                        elif self.pitch_rate < 0 and y < h // 2:  # 低头 ➜ 补上方
                            pass
                        else:
                            continue


                y_end = min(y + self.grid_size, h)
                x_end = min(x + self.grid_size, w)
                block_mag = mag[y:y_end, x:x_end]
                block_ang = ang[y:y_end, x:x_end]

                if block_mag.size == 0:
                    continue

                max_val = np.max(block_mag)
                if max_val > self.grad_thresh:
                    pt = np.unravel_index(np.argmax(block_mag), block_mag.shape)
                    kp_y = y + pt[0]
                    kp_x = x + pt[1]
                    keypoints.append((kp_x, kp_y))
                    orientations.append(block_ang[pt[0], pt[1]])

        return np.array(keypoints, dtype=np.float32), np.array(orientations)

    def image_callback(self, msg):
        try:
            # 计算梯度图和方向图
            curr_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            mag, ang, enhanced = self._compute_gradient(gray) 

            # 初始化特征点
            if self.prev['gray'] is None: # 若是第一帧或者上一帧状态跟踪丢失
                self.prev['kps'], self.prev['orient'] = self._uniform_feature_detection(mag, ang) # 检测特征点
                self.prev['gray'] = enhanced.copy()
                self.prev['frame'] = curr_frame.copy()
                self.prev['feature_count'] = len(self.prev['kps'])
                self.prev['new_mask'] = np.array([False] * len(self.prev['kps']))
                rospy.loginfo(f"Initialized with {len(self.prev['kps'])} features")
                return

            if len(self.prev['kps']) == 0:
                self.prev['gray'] = None
                return

            p1, st1, _ = cv2.calcOpticalFlowPyrLK(
                self.prev['gray'], enhanced, self.prev['kps'], None, **self.lk_params)

            valid = (st1.ravel() == 1)
            if not np.any(valid):
                rospy.logwarn("No valid features tracked, resetting...")
                self.prev['gray'] = None
                return

            valid_kps = p1[valid] # 当前帧跟踪有效的点
            curr_orient = np.zeros(len(valid_kps)) # 当前帧跟踪有效的点的方向
            for i, (x, y) in enumerate(valid_kps):
                y_idx = min(int(round(y)), ang.shape[0] - 1)
                x_idx = min(int(round(x)), ang.shape[1] - 1)
                curr_orient[i] = ang[y_idx, x_idx]

            prev_orient_valid = self.prev['orient'][valid]
            prev_new_mask = self.prev['new_mask'][valid]

            orient_diff = np.abs(curr_orient - prev_orient_valid)
            orient_diff = np.minimum(orient_diff, 360 - orient_diff)
            orient_mask = (orient_diff < self.orient_thresh) | (prev_new_mask == True)

            final_kps = valid_kps[orient_mask]
            prev_kps = self.prev['kps'][valid][orient_mask]
            final_orient = curr_orient[orient_mask]

            # === 自动局部补点逻辑 ===
            num_to_add = self.target_features - len(final_kps)
            new_mask = np.array([False] * len(final_kps))
            if num_to_add > 0:
                new_kps, new_orient = self._uniform_feature_detection(mag, ang, existing_pts=final_kps)
                if len(new_kps) > 0:
                    final_kps = np.vstack([final_kps, new_kps])
                    prev_kps = np.vstack([prev_kps, new_kps])
                    final_orient = np.concatenate([final_orient, new_orient])
                    new_mask = np.concatenate([new_mask, np.array([True] * len(new_kps))])
                rospy.loginfo(f"Added {len(new_kps)} new features, total now: {len(final_kps)}")

            self.prev['gray'] = enhanced.copy()
            self.prev['kps'] = final_kps
            self.prev['orient'] = final_orient
            self.prev['feature_count'] = len(final_kps)
            self.prev['frame'] = curr_frame.copy()
            self.prev['new_mask'] = new_mask

            vis = curr_frame.copy()
            for pt1, pt0 in zip(final_kps, prev_kps):
                pt1_int = tuple(int(v) for v in pt1)
                pt0_int = tuple(int(v) for v in pt0)
                cv2.circle(vis, pt1_int, 2, (0, 255, 255), -1)
                cv2.line(vis, pt0_int, pt1_int, (0, 200, 0), 1)

            cv2.imshow("Thermal Feature Tracker", vis)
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
