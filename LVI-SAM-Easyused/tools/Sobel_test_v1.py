#!/usr/bin/env python3
import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

class ThermalTrackerROS:
    def __init__(self):
        # ROS初始化
        self.bridge = CvBridge()
        self.image_sub = rospy.Subscriber(
            "/thermal_image_raw", 
            Image, 
            self.image_callback,
            queue_size=1,
            buff_size=2**24
        )
        
        # 跟踪参数
        self.grad_thresh = 25      # 梯度阈值
        self.orient_thresh = 20    # 方向约束阈值(度)
        self.min_features = 50     # 最小特征点数，低于此值重新检测
        self.grid_size = 20        # 特征检测网格大小
        
        # KLT光流配置
        self.lk_params = dict(
            winSize=(31, 31),      # 大窗口适应低纹理
            maxLevel=3,            # 金字塔层数
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
        )
        
        # 跟踪状态
        self.prev = {
            'gray': None,
            'kps': None,
            'orient': None,
            'frame': None  # 存储上一帧彩色图像
        }

    def _compute_gradient(self, gray):
        """增强型梯度计算"""
        blurred = cv2.GaussianBlur(gray, (5,5), 1.5)
        gx = cv2.Scharr(blurred, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(blurred, cv2.CV_32F, 0, 1)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        return mag, ang

    def _detect_robust_features(self, mag, ang):
        """鲁棒特征选择策略"""
        mask = np.zeros_like(mag, dtype=np.uint8)
        h, w = mag.shape
        
        for y in range(0, h, self.grid_size):
            for x in range(0, w, self.grid_size):
                patch = mag[y:min(y+self.grid_size, h), x:min(x+self.grid_size, w)]
                if patch.size == 0:
                    continue
                max_val = np.max(patch)
                if max_val > self.grad_thresh:
                    yy, xx = np.unravel_index(np.argmax(patch), patch.shape)
                    mask[y+yy, x+xx] = 1
        
        y, x = np.where(mask)
        if len(y) == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros(0)
        
        # 安全访问角度
        y_clip = np.clip(y, 0, ang.shape[0]-1)
        x_clip = np.clip(x, 0, ang.shape[1]-1)
        orient = ang[y_clip, x_clip]
        
        return np.column_stack((x, y)).astype(np.float32), orient

    def _draw_feature_matches(self, prev_frame, curr_frame, prev_kps, curr_kps):
        """双帧特征匹配可视化"""
        h, w = prev_frame.shape[:2]
        composite = np.zeros((h, w*2, 3), dtype=np.uint8)
        
        # 放置两帧图像
        composite[:, :w] = prev_frame
        composite[:, w:] = curr_frame
        
        # 调整当前帧特征点坐标
        offset = np.array([[w, 0]])
        curr_kps_adj = curr_kps + offset
        
        # 绘制匹配线和特征点
        for p1, p2 in zip(prev_kps, curr_kps_adj):
            a = tuple(p1.astype(int))
            b = tuple(p2.astype(int))
            cv2.line(composite, a, b, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.circle(composite, a, 3, (0, 0, 255), -1)  # 上一帧：红色
            cv2.circle(composite, b, 3, (0, 255, 255), -1)  # 当前帧：黄色
        
        # 添加帧标识
        cv2.putText(composite, "Previous Frame", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(composite, "Current Frame", (w+10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # 显示特征点数量
        text = f"Matched Features: {len(curr_kps)}"
        cv2.putText(composite, text, (w//2-100, h-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 196, 255), 2)
        
        return composite

    def image_callback(self, msg):
        try:
            # 转换ROS图像为OpenCV格式
            curr_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            
            # 计算梯度场
            mag, ang = self._compute_gradient(gray)
            
            # 首帧初始化或特征点太少时重新检测
            if self.prev['gray'] is None or (self.prev['kps'] is not None and len(self.prev['kps']) < self.min_features):
                self.prev['kps'], self.prev['orient'] = self._detect_robust_features(mag, ang)
                self.prev['gray'] = gray
                self.prev['frame'] = curr_frame
                rospy.loginfo(f"Detected new features: {len(self.prev['kps'])}")
                return
            
            # 双向LKT跟踪
            if len(self.prev['kps']) == 0:
                self.prev['gray'] = None  # 触发重新检测
                return
                
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(
                self.prev['gray'], gray, self.prev['kps'], None, **self.lk_params)
            
            # 反向验证
            p0r, st0r, _ = cv2.calcOpticalFlowPyrLK(
                gray, self.prev['gray'], p1, None, **self.lk_params)
            
            # 一致性检查
            dist = np.linalg.norm(self.prev['kps'] - p0r, axis=1)
            valid = (st1.ravel() == 1) & (st0r.ravel() == 1) & (dist < 1.5)
            
            if not np.any(valid):
                rospy.logwarn("No valid features tracked, resetting...")
                self.prev['gray'] = None  # 触发重新检测
                return
            
            # 获取当前方向 - 确保形状匹配
            curr_orient = np.zeros(np.sum(valid))
            valid_kps = p1[valid]
            for i, (x, y) in enumerate(valid_kps):
                y_idx = min(int(round(y)), ang.shape[0]-1)
                x_idx = min(int(round(x)), ang.shape[1]-1)
                curr_orient[i] = ang[y_idx, x_idx]
            
            # 方向一致性检查
            orient_diff = np.abs(curr_orient - self.prev['orient'][valid])
            orient_diff = np.minimum(orient_diff, 360 - orient_diff)
            orient_mask = orient_diff < self.orient_thresh
            
            # 更新有效点
            final_kps = valid_kps[orient_mask]
            prev_kps = self.prev['kps'][valid][orient_mask]
            
            # 更新状态
            self.prev['gray'] = gray.copy()
            self.prev['kps'] = final_kps
            self.prev['orient'] = curr_orient[orient_mask]
            
            # 双帧匹配可视化
            if len(final_kps) > 0:
                vis = self._draw_feature_matches(self.prev['frame'], curr_frame, prev_kps, final_kps)
                cv2.imshow("Thermal Feature Tracker", vis)
                cv2.waitKey(1)
            
            self.prev['frame'] = curr_frame  # 更新存储的上一帧

        except Exception as e:
            rospy.logerr(f"Processing error: {str(e)}")
            self.prev['gray'] = None  # 出错时重置

if __name__ == "__main__":
    rospy.init_node("thermal_feature_tracker")
    tracker = ThermalTrackerROS()
    rospy.spin()
    cv2.destroyAllWindows()