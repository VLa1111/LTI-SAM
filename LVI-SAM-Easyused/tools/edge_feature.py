import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize

def read_image(image_path):
    """读取图像并转换为灰度图"""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def calculate_gradient_magnitude(image, sigma):
    """计算图像的Sobel梯度幅值"""
    # 高斯滤波
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    
    # 计算Sobel梯度
    sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    
    # 计算梯度幅值
    gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
    
    # 归一化到0-255
    gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    return gradient_magnitude

def multi_scale_processing(image, sigmas):
    """多尺度处理：生成缩放后的图像和对应的梯度图"""
    scaled_images = []
    gradient_images = []
    current_image = image.copy()
    
    for sigma in sigmas:
        # 保存当前尺度的图像
        scaled_images.append(current_image)
        
        # 计算当前尺度的梯度图
        gradient = calculate_gradient_magnitude(current_image, sigma)
        gradient_images.append(gradient)
        
        # 图像尺寸缩小为上一层的1/2
        current_image = cv2.resize(current_image, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    
    return scaled_images, gradient_images

def visualize_results(original_image, scaled_images, gradient_images, sigmas):
    """以真实尺寸比例可视化原始图像、多尺度缩放图像和对应的梯度图"""
    num_scales = len(sigmas)
    
    # 创建一个2行的网格布局
    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(2, num_scales + 1, figure=fig, 
                           height_ratios=[1, 1], 
                           # 修正后的width_ratios语法
                           width_ratios=[original_image.shape[1]] + [img.shape[1] for img in scaled_images])
    
    # 计算第一行各图像的最大高度（用于对齐）
    max_height_row1 = max([img.shape[0] for img in [original_image] + scaled_images])
    
    # 计算第二行各图像的最大高度（用于对齐）
    max_height_row2 = max([img.shape[0] for img in gradient_images])
    
    # 显示原始图像
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(original_image, cmap='gray')
    ax1.set_title('原始图像')
    ax1.axis('off')
    
    # 显示缩放后的图像
    for i, img in enumerate(scaled_images):
        ax = fig.add_subplot(gs[0, i + 1])
        ax.imshow(img, cmap='gray')
        ax.set_title(f'缩放图像 σ={sigmas[i]}\n({img.shape[1]}×{img.shape[0]})')
        ax.axis('off')
    
    # 添加空白占位
    ax_placeholder = fig.add_subplot(gs[1, 0])
    ax_placeholder.imshow(np.zeros_like(original_image), cmap='gray')
    ax_placeholder.axis('off')
    
    # 显示各尺度梯度图，保持与第一行图像的宽度比例
    for i, (gradient, sigma) in enumerate(zip(gradient_images, sigmas)):
        ax = fig.add_subplot(gs[1, i + 1])
        ax.imshow(gradient, cmap='viridis')
        ax.set_title(f'梯度图 σ={sigma}\n({gradient.shape[1]}×{gradient.shape[0]})')
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()

def main(image_path):
    """主函数"""
    try:
        # 读取图像
        image = read_image(image_path)
        
        # 多尺度处理
        sigmas = [1, 1.5, 1.8]
        scaled_images, gradient_images = multi_scale_processing(image, sigmas)
        
        # 可视化结果
        visualize_results(image, scaled_images, gradient_images, sigmas)
        
    except Exception as e:
        print(f"程序运行出错: {e}")

if __name__ == "__main__":
    # 指定图像路径，替换为您自己的图像路径
    image_path = "/home/jackson/Tool_Box/save_img/frame_00000.png"
    main(image_path)