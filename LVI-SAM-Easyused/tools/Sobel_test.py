#!/usr/bin/env python3
import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image, Imu
from cv_bridge import CvBridge
from collections import defaultdict
import math

class TemporalFilter:
    def __init__(self, alpha=0.6, decay=0.9, stability_thresh=0.3):
        self.alpha = alpha
        self.decay = decay
        self.thresh = stability_thresh
        self.history = None
        
    def apply(self, current):
        if self.history is None:
            self.history = current.copy()
            return current
            
        # Motion consistency detection
        diff = np.abs(current - self.history)
        mask = (diff < self.thresh * np.max(current))
        
        # Adaptive update
        updated = np.where(mask,
                         self.alpha * current + (1 - self.alpha) * self.history,
                         current)
        
        self.history = updated * self.decay
        return updated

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

        # IMU data handling
        self.yaw_rate = 0.0
        self.pitch_rate = 0.0
        self.imu_lowpass_alpha = 0.5

        # Feature tracking parameters
        self.grad_thresh = 30
        self.orient_thresh = 10
        self.target_features = 800
        self.grid_size = 40
        self.min_lifetime = 3
        self.stable_feature_thresh = 6
        self.max_new_features = 100

        # Optical flow parameters
        self.lk_params = dict(
            winSize=(31, 31),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
        )

        # State management
        self.prev = {
            'gray': None,
            'kps': None,
            'orient': None,
            'frame': None,
            'feature_count': 0,
            'lifetime': None
        }

        # Temporal filter for gradient stability
        self.temporal_filter = TemporalFilter(alpha=0.7, decay=0.85, stability_thresh=0.25)

    def imu_callback(self, msg):
        new_yaw = msg.angular_velocity.z
        new_pitch = msg.angular_velocity.y
        self.yaw_rate = self.imu_lowpass_alpha * self.yaw_rate + (1 - self.imu_lowpass_alpha) * new_yaw
        self.pitch_rate = self.imu_lowpass_alpha * self.pitch_rate + (1 - self.imu_lowpass_alpha) * new_pitch

    def _enhance_thermal_image(self, gray):
        """Multi-stage thermal image enhancement"""
        # Stage 1: CLAHE for local contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Stage 2: Hybrid denoising
        bilateral = cv2.bilateralFilter(enhanced, 9, 75, 75)
        non_local = cv2.fastNlMeansDenoising(bilateral, None, h=10, templateWindowSize=7, searchWindowSize=21)
        
        return non_local

    def _compute_gradient(self, gray):
        """Multi-scale gradient computation with temporal stability"""
        enhanced = self._enhance_thermal_image(gray)
        
        # Small scale (edge preservation)
        small_scale = cv2.GaussianBlur(enhanced, (3, 3), 0)
        gx_small = cv2.Scharr(small_scale, cv2.CV_32F, 1, 0)
        gy_small = cv2.Scharr(small_scale, cv2.CV_32F, 0, 1)
        
        # Large scale (noise suppression)
        large_scale = cv2.bilateralFilter(enhanced, 9, 75, 75)
        gx_large = cv2.Scharr(large_scale, cv2.CV_32F, 1, 0)
        gy_large = cv2.Scharr(large_scale, cv2.CV_32F, 0, 1)
        
        # Adaptive fusion
        mag_small, ang = cv2.cartToPolar(gx_small, gy_small, angleInDegrees=True)
        mag_large, _ = cv2.cartToPolar(gx_large, gy_large, angleInDegrees=True)
        mag = 0.7 * mag_small + 0.3 * mag_large
        
        
        # Dynamic thresholding
        valid_pixels = mag[mag > 0]
        if len(valid_pixels) > 0:
            grad_thresh = np.percentile(valid_pixels, 25)
            mag[mag < grad_thresh] = 0
        
        # Morphological refinement
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mag = cv2.morphologyEx(mag, cv2.MORPH_OPEN, kernel)
        
        # Temporal stabilization
        mag = self.temporal_filter.apply(mag)
        cv2.imshow("Thermal Feature Tracker", mag)
        cv2.waitKey(1)

        return mag, ang, enhanced

    def _check_thermal_consistency(self, pt, enhanced):
        """Verify thermal gradient validity"""
        x, y = int(pt[0]), int(pt[1])
        patch = enhanced[max(0, y-2):y+3, max(0, x-2):x+3]
        return np.std(patch) > 5  # Exclude uniform temperature regions

    def _uniform_feature_detection(self, mag, ang, existing_pts=None):
        """Grid-based feature detection with thermal validation"""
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

                # Motion-adaptive sampling
                if existing_pts is not None:
                    priority_region = False
                    if abs(self.yaw_rate) > abs(self.pitch_rate):
                        if self.yaw_rate > 0:
                            priority_region = x < w * 2 // 3
                        elif self.yaw_rate < 0:
                            priority_region = x > w // 3
                    elif abs(self.pitch_rate) > 0.05:
                        if self.pitch_rate > 0:
                            priority_region = y > h // 3
                        elif self.pitch_rate < 0:
                            priority_region = y < h * 2 // 3
                    
                    if not priority_region and np.random.rand() > 0.8:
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
                    
                    # Thermal consistency check
                    if not self._check_thermal_consistency((kp_x, kp_y), mag):
                        continue

                    # Local gradient uniformity
                    local_mag = mag[max(0, kp_y-1):min(kp_y+2, h), 
                                   max(0, kp_x-1):min(kp_x+2, w)]
                    if np.std(local_mag) < 5:
                        continue

                    # Distance check for existing points
                    if existing_pts is not None:
                        min_dist = np.min(np.linalg.norm(existing_pts - np.array([kp_x, kp_y]), axis=1))
                        if min_dist < self.grid_size // 2:
                            continue

                    keypoints.append((kp_x, kp_y))
                    orientations.append(block_ang[pt[0], pt[1]])

        return np.array(keypoints, dtype=np.float32), np.array(orientations)

    def image_callback(self, msg):
        try:
            curr_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            mag, ang, enhanced = self._compute_gradient(gray)

            # Initialize if first frame
            if self.prev['gray'] is None:
                self.prev['kps'], self.prev['orient'] = self._uniform_feature_detection(mag, ang)
                self.prev['gray'] = enhanced.copy()
                self.prev['frame'] = curr_frame.copy()
                self.prev['feature_count'] = len(self.prev['kps'])
                self.prev['lifetime'] = np.ones(len(self.prev['kps']), dtype=np.int32)
                rospy.loginfo(f"Initialized with {len(self.prev['kps'])} features")
                return

            # Skip if no features to track
            if len(self.prev['kps']) == 0:
                self.prev['gray'] = None
                return

            # Optical flow tracking
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(
                self.prev['gray'], enhanced, self.prev['kps'], None, **self.lk_params)

            # Validate tracked points
            valid = (st1.ravel() == 1)
            if not np.any(valid):
                rospy.logwarn("No valid features tracked, resetting...")
                self.prev['gray'] = None
                return
            
            # Orientation consistency check
            valid_kps = p1[valid] 
            curr_orient = np.zeros(len(valid_kps))
            for i, (x, y) in enumerate(valid_kps):
                y_idx = min(int(round(y)), ang.shape[0] - 1)
                x_idx = min(int(round(x)), ang.shape[1] - 1)
                curr_orient[i] = ang[y_idx, x_idx]

            prev_orient_valid = self.prev['orient'][valid]
            prev_lifetime_valid = self.prev['lifetime'][valid]

            orient_diff = np.abs(curr_orient - prev_orient_valid)
            orient_diff = np.minimum(orient_diff, 360 - orient_diff)
            orient_mask = (orient_diff < self.orient_thresh) | (prev_lifetime_valid < self.min_lifetime)

            # Update feature states
            final_kps = valid_kps[orient_mask]
            prev_kps = self.prev['kps'][valid][orient_mask]
            final_orient = curr_orient[orient_mask]
            final_lifetime = prev_lifetime_valid[orient_mask] + 1

            # Feature replenishment
            num_to_add = min(self.target_features - len(final_kps), self.max_new_features)
            if num_to_add > 0:
                new_kps, new_orient = self._uniform_feature_detection(mag, ang, existing_pts=final_kps)
                if len(new_kps) > num_to_add:
                    indices = np.random.choice(len(new_kps), num_to_add, replace=False)
                    new_kps = new_kps[indices]
                    new_orient = new_orient[indices]
                
                if len(new_kps) > 0:
                    final_kps = np.vstack([final_kps, new_kps])
                    prev_kps = np.vstack([prev_kps, new_kps])
                    final_orient = np.concatenate([final_orient, new_orient])
                    final_lifetime = np.concatenate([final_lifetime, np.ones(len(new_kps), dtype=np.int32)])

            # Update state
            self.prev.update({
                'gray': enhanced.copy(),
                'kps': final_kps,
                'orient': final_orient,
                'lifetime': final_lifetime,
                'feature_count': len(final_kps),
                'frame': curr_frame.copy()
            })

            # Visualization
            vis = curr_frame.copy()
            for i, (pt1, pt0) in enumerate(zip(final_kps, prev_kps)):
                pt1_int = tuple(int(v) for v in pt1)
                pt0_int = tuple(int(v) for v in pt0)
                
                if final_lifetime[i] >= self.stable_feature_thresh:
                    color = (0, 255, 0)  # Green for stable features
                    cv2.circle(vis, pt1_int, 2, color, -1)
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