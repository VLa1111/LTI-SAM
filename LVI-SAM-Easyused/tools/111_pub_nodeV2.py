#!/usr/bin/env python
import rospy
import cv2
import numpy as np
import pywt
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError


class RobustThermalProcessor:
    def __init__(self):
        # 时域滤波参数初始化
        self.prev_edges = None
        self.alpha = 0.6  # 当前帧权重

        # 算法参数配置
        self.params = {
            'bright_threshold': 200,
            'dark_max': 180,
            'clahe_clip': 2.5,
            'clahe_grid': (64, 64),
            'wavelet': 'bior2.2',
            'wavelet_level': 1,
            'noise_factor': 1.8,
            'canny_ratio': 0.4,
            'min_grad': 15
        }

    def _dynamic_range_compression(self, img):
        """动态范围压缩（带输入校验）"""
        if img is None or img.dtype != np.uint8:
            raise ValueError("无效的输入图像")

        # 高光区检测
        _, bright_mask = cv2.threshold(img, self.params['bright_threshold'], 255, cv2.THRESH_BINARY)
        bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        # 分区处理
        dark_zone = cv2.bitwise_and(img, 255 - bright_mask)
        processed_dark = cv2.normalize(dark_zone, None, 0, self.params['dark_max'], cv2.NORM_MINMAX)
        return cv2.add(processed_dark, cv2.bitwise_and(img, bright_mask))

    def _wavelet_denoise(self, img):
        """小波降噪（带异常捕获）"""
        try:
            coeffs = pywt.wavedec2(img.astype(np.float32),
                                   self.params['wavelet'],
                                   level=self.params['wavelet_level'])

            # 分层阈值计算
            thresholds = []
            for i in range(1, len(coeffs)):
                sigma = np.median(np.abs(coeffs[i])) / 0.6745 * self.params['noise_factor']
                thresholds.append(sigma * np.sqrt(2 * np.log(img.size)))

            # 系数处理
            coeffs_thresh = [coeffs[0]]
            for i, thresh in enumerate(thresholds, 1):
                coeffs_thresh.append(tuple(
                    pywt.threshold(c, thresh, 'soft') for c in coeffs[i]
                ))

            # 重构图像
            denoised = pywt.waverec2(coeffs_thresh, self.params['wavelet'])
            return np.clip(denoised[:img.shape[0], :img.shape[1]], 0, 255).astype(np.uint8)
        except Exception as e:
            rospy.logerr(f"小波降噪失败: {str(e)}")
            return img  # 返回原始图像作为降级方案

    def _adaptive_edge_detection(self, img):
        """自适应边缘检测"""
        # 梯度计算
        grad_x = cv2.Scharr(img, cv2.CV_64F, 1, 0)
        grad_y = cv2.Scharr(img, cv2.CV_64F, 0, 1)
        grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

        # 动态阈值计算
        min_grad = np.std(grad_mag)
        valid_grad = grad_mag[grad_mag > min_grad]
        # valid_grad = grad_mag[grad_mag > self.params['min_grad']]
        if valid_grad.size == 0:
            return np.zeros_like(img, dtype=np.uint8)

        high_thresh = np.percentile(valid_grad, 85)
        low_thresh = min_grad
        # low_thresh = max(min_grad, high_thresh * self.params['canny_ratio'])
        # low_thresh = max(self.params['min_grad'], high_thresh * self.params['canny_ratio'])

        # Canny检测
        edges = cv2.Canny(img, low_thresh, high_thresh)

        # 时域稳定
        if self.prev_edges is not None:
            edges = cv2.addWeighted(edges, self.alpha, self.prev_edges, 1 - self.alpha, 0)
        self.prev_edges = edges.copy()
        return edges

    def process_image(self, raw_img):
        """完整的处理流程"""
        try:
            # 处理流水线
            compressed = self._dynamic_range_compression(raw_img)
            denoised = self._wavelet_denoise(compressed)

            # CLAHE增强
            clahe = cv2.createCLAHE(clipLimit=self.params['clahe_clip'],
                                    tileGridSize=self.params['clahe_grid'])
            clahe_img = clahe.apply(denoised)

            # 边缘检测
            edges = self._adaptive_edge_detection(clahe_img)

            # 融合输出（保持单通道）
            return cv2.addWeighted(clahe_img, 0.6, edges, 0.4, 0)
        except Exception as e:
            rospy.logerr(f"图像处理流程中断: {str(e)}")
            return raw_img  # 返回原始图像作为保底


class ThermalImageProcessorNode:
    def __init__(self):
        # 初始化节点
        rospy.init_node('thermal_image_processor', anonymous=True)
        
        # 创建处理器
        self.processor = RobustThermalProcessor()
        self.bridge = CvBridge()
        
        # 创建发布者
        self.image_pub = rospy.Publisher('/canny_edge_merge_img', Image, queue_size=10)
        
        # 订阅原始热图像
        self.image_sub = rospy.Subscriber('/thermal_image_raw', Image, self.callback)
        
        rospy.loginfo("热图像处理节点已启动，订阅 /thermal_image_raw, 发布 /canny_edge_merge_img")

    def decode_thermal_image(self, msg):
        """从ROS消息中解码热图像"""
        try:
            # 使用cv_bridge尝试转换图像
            if msg.encoding == 'mono8':
                cv_image = self.bridge.imgmsg_to_cv2(msg, "mono8")
            elif msg.encoding == 'mono16':
                cv_image = self.bridge.imgmsg_to_cv2(msg, "mono16")
                cv_image = cv2.normalize(cv_image, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            elif msg.encoding == 'bgr8' or msg.encoding == 'rgb8':
                cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            elif msg.encoding == '8UC3':
            #     cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            #     cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            # else:
            #     # 尝试使用cv_bridge默认转换
            #     cv_image = self.bridge.imgmsg_to_cv2(msg)
            #     if len(cv_image.shape) > 2:
            #         cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            #     if cv_image.dtype != np.uint8:
            #         cv_image = cv2.normalize(cv_image, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                cv_image = self.bridge.imgmsg_to_cv2(msg)
                # 然后转换为灰度图
                if len(cv_image.shape) > 2:
                    cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            else:
                # 尝试使用cv_bridge默认转换
                cv_image = self.bridge.imgmsg_to_cv2(msg)
                if len(cv_image.shape) > 2:
                    cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
                if cv_image.dtype != np.uint8:
                    cv_image = cv2.normalize(cv_image, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                    
            return cv_image
            
        except CvBridgeError as e:
            rospy.logerr(f"CvBridge转换失败: {str(e)}")
            return None

    def callback(self, msg):
        """处理接收到的热图像消息"""
        try:
            # 解码图像
            raw_img = self.decode_thermal_image(msg)
            if raw_img is None:
                rospy.logerr("无法解码图像数据")
                return

            # 处理图像
            processed = self.processor.process_image(raw_img)

            # 验证输出
            if processed.dtype != np.uint8:
                rospy.logerr(f"输出格式异常: {processed.dtype}")
                return

            # 发布处理后的图像
            processed_msg = self.bridge.cv2_to_imgmsg(processed, "mono8")
            processed_msg.header = msg.header
            self.image_pub.publish(processed_msg)
            
        except Exception as e:
            rospy.logerr(f"处理失败: {str(e)}")


if __name__ == "__main__":
    try:
        processor_node = ThermalImageProcessorNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass