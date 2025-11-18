import rosbag
import cv2
import numpy as np
from tqdm import tqdm
import pywt
import traceback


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
            print(f"小波降噪失败: {str(e)}")
            return img  # 返回原始图像作为降级方案

    def _adaptive_edge_detection(self, img):
        """自适应边缘检测"""
        # 梯度计算
        grad_x = cv2.Scharr(img, cv2.CV_64F, 1, 0)
        grad_y = cv2.Scharr(img, cv2.CV_64F, 0, 1)
        grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

        # 动态阈值计算
        valid_grad = grad_mag[grad_mag > self.params['min_grad']]
        if valid_grad.size == 0:
            return np.zeros_like(img, dtype=np.uint8)

        high_thresh = np.percentile(valid_grad, 85)
        low_thresh = max(self.params['min_grad'], high_thresh * self.params['canny_ratio'])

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
            print(f"图像处理流程中断: {str(e)}")
            return raw_img  # 返回原始图像作为保底


def decode_thermal_image(msg):
    """健壮的红外图像解码方法"""
    try:
        # 基础校验
        if not hasattr(msg, 'data') or len(msg.data) == 0:
            raise ValueError("空数据消息")
        if msg.width <= 0 or msg.height <= 0:
            raise ValueError(f"无效尺寸: {msg.width}x{msg.height}")

        # 转换数据缓冲区
        data = np.frombuffer(msg.data, np.uint8)

        # 按编码格式处理
        if msg.encoding == '8UC3':
            expected_size = msg.width * msg.height * 3
            if len(data) != expected_size:
                raise ValueError(f"8UC3数据长度不匹配: 预期{expected_size} 实际{len(data)}")
            return cv2.cvtColor(data.reshape(msg.height, msg.width, 3), cv2.COLOR_BGR2GRAY)

        elif msg.encoding in ['16UC1', 'mono16']:
            expected_size = msg.width * msg.height * 2
            if len(data) != expected_size:
                raise ValueError(f"16位数据长度不匹配: 预期{expected_size} 实际{len(data)}")
            img_16bit = np.frombuffer(data, np.uint16).reshape(msg.height, msg.width)
            return cv2.normalize(img_16bit, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

        else:  # 通用解码
            img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError("OpenCV解码失败")
            if img.shape != (msg.height, msg.width):
                img = cv2.resize(img, (msg.width, msg.height))
            return img
    except Exception as e:
        print(f"图像解码失败: {str(e)}")
        return None


def process_thermal_bag(input_path, output_path):
    processor = RobustThermalProcessor()

    with rosbag.Bag(input_path, 'r') as in_bag, rosbag.Bag(output_path, 'w') as out_bag:
        # 处理非图像数据
        for topic, msg, t in in_bag.read_messages(topics=['/velodyne_points', '/handsfree/imu']):
            out_bag.write(topic, msg, t)

        # 处理热成像数据
        thermal_topics = ['/thermal_image_raw']
        total = sum(in_bag.get_message_count(t) for t in thermal_topics)

        with tqdm(total=total, desc="处理进度", unit="帧") as pbar:
            for topic, msg, t in in_bag.read_messages(topics=thermal_topics):
                try:
                    # 解码图像
                    raw_img = decode_thermal_image(msg)
                    if raw_img is None:
                        raise ValueError("无法解码图像数据")

                    # 处理图像
                    processed = processor.process_image(raw_img)

                    # 验证输出
                    if processed.dtype != np.uint8 or processed.shape != (msg.height, msg.width):
                        raise ValueError(f"输出格式异常: {processed.dtype} {processed.shape}")

                    # 封装消息
                    out_msg = msg
                    out_msg.data = processed.tobytes()
                    out_msg.encoding = 'mono8'
                    out_msg.step = msg.width  # 单通道步长

                    out_bag.write(topic, out_msg, t)
                    pbar.update(1)

                except Exception as e:
                    print(f"帧处理失败 @ {t.to_sec():.2f}s: {str(e)}\n{traceback.format_exc()}")
                    # 写入原始消息保序
                    out_bag.write(topic, msg, t)
                    pbar.update(1)


if __name__ == "__main__":
    input_bag = r"/media/jackson/T7 Shield/ViViD++/indoor/dark_robust/dark_robust.bag"
    output_bag = r"/media/jackson/T7 Shield/ViViD++/indoor/dark_robust/dark_robust_new.bag"
    process_thermal_bag(input_bag, output_bag)
