#!/bin/bash

# 判断文件是否存在
if [ -f "lvi_sam_lidar_mapping_odometry.tum" ]; then
    echo "文件 lvi_sam_lidar_mapping_odometry.tum 存在，开始评估..."
else
    echo "文件 lvi_sam_lidar_mapping_odometry.tum 不存在，先生成文件..."
    # 从 bag 文件生成 TUM 格式轨迹，不显示可视化
    evo_traj bag global_traj.bag /lvi_sam/lidar/mapping/odometry --save_as_tum --quiet
fi

# 执行评估命令，移除可视化参数 (-va)，添加 --plot_mode none
evo_ape tum door_02.txt lvi_sam_lidar_mapping_odometry.tum -va