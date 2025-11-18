#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np
import cv2

class ThermalImageProcessor:
    def __init__(self):
        self.bridge = CvBridge()
        self.pub = rospy.Publisher("/thermal_image_mono", Image, queue_size=10)
        rospy.Subscriber("/thermal_image_raw", Image, self.image_callback)
        rospy.loginfo("ThermalImageProcessor 节点已启动，订阅 /thermal_image_raw 并发布 /thermal_image_mono")

    def decode_thermal(self, msg):
        """处理被错误标记为8UC3的单通道热图像"""
        try:
            if msg.encoding == "8UC3":
                img_data = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                    msg.height, msg.step // 3, 3)[:, :, 0]
                if np.max(img_data) == 0:
                    img_data = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                        msg.height, msg.width, 3)[:, :, 0]
                return img_data
            else:
                return self.bridge.imgmsg_to_cv2(msg, "mono8")
        except Exception as e:
            rospy.logwarn(f"图像解码失败: {e}")
            return None

    def image_callback(self, msg):
        cv_image = self.decode_thermal(msg)
        if cv_image is None:
            return

        if cv_image.dtype != np.uint8:
            cv_image = cv2.normalize(
                cv_image, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

        new_msg = self.bridge.cv2_to_imgmsg(cv_image, encoding="mono8")
        new_msg.header = msg.header
        self.pub.publish(new_msg)

if __name__ == "__main__":
    rospy.init_node("thermal_image_processor", anonymous=True)
    processor = ThermalImageProcessor()
    rospy.spin()

