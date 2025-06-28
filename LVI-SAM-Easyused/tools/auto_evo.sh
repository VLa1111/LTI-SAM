#!/bin/bash

# 算法测试与评估自动化脚本
# 使用方法: ./run_evaluation.sh

# 默认参数
ROOT_DIR="/media/eason/ZHITAI-SSD/AutoEVO" # 根目录
PROJECT_DIR="/home/eason/KLT_ws" # 项目目录
# 数据集和结果目录
# 注意：请根据实际情况修改以下路径
# 这些路径是示例，可能需要根据你的系统和项目结构进行调整
# 例如，如果你的数据集存放在其他位置，请修改 DATASETS_DIR 和 RESULTS_DIR
# 如果你的评估脚本存放在其他位置，请修改 EVAL_DIR 和 PROJECT_DIR
DATASETS_DIR="/media/eason/ZHITAI-SSD/AutoEVO/datasets"  # 数据集存放目录
RESULTS_DIR="$ROOT_DIR/results"    # 结果存放目录
RUNS_PER_DATASET=5             # 每个数据集运行次数
LAUNCH_FILE="common_pub.launch" # ROS启动文件

EVAL_DIR="$PROJECT_DIR/src/lti-sam/LVI-SAM-Easyused/tools"    # Evo评估脚本

GT_DIR="/media/eason/ZHITAI-SSD/AutoEVO/GroundTruth" # Ground Truth目录
# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m' # No Color

# 帮助函数
function show_help {
    echo "使用方法: $0 [选项]"
    echo "选项:"
    echo "  -d 数据集目录      指定包含rosbag文件的目录 (默认: $DATASETS_DIR)"
    echo "  -o 输出目录        指定结果保存目录 (默认: $RESULTS_DIR)"
    echo "  -r 运行次数        每个数据集运行的次数 (默认: $RUNS_PER_DATASET)"
    echo "  -h                 显示此帮助信息"
    exit 1
}

# 计算平均值
function calculate_average {
    local values=("$@")
    local sum=0
    local count=0
    
    for value in "${values[@]}"; do
        if [[ "$value" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
            sum=$(echo "$sum + $value" | bc -l)
            ((count++))
        fi
    done
    
    if [ $count -gt 0 ]; then
        echo "scale=4; $sum / $count" | bc -l
    else
        echo "0"
    fi
}

# 解析命令行参数
while getopts "d:o:r:h" opt; do
    case $opt in
        d)
            DATASETS_DIR="$OPTARG"
            ;;
        o)
            RESULTS_DIR="$OPTARG"
            ;;
        r)
            RUNS_PER_DATASET="$OPTARG"
            ;;
        h)
            show_help
            ;;
        \?)
            echo "无效选项: -$OPTARG" >&2
            show_help
            ;;
    esac
done

# 检查目录是否存在
if [ ! -d "$DATASETS_DIR" ]; then
    echo -e "${RED}错误: 数据集目录 '$DATASETS_DIR' 不存在!${NC}"
    exit 1
fi

# 创建结果目录
mkdir -p "$RESULTS_DIR"
echo -e "${GREEN}结果将保存在: $RESULTS_DIR${NC}"

# 获取所有rosbag文件
ROSBAG_FILES=($(find "$DATASETS_DIR" -name "*.bag" | sort))
if [ ${#ROSBAG_FILES[@]} -eq 0 ]; then
    echo -e "${RED}错误: 在 '$DATASETS_DIR' 目录下未找到rosbag文件!${NC}"
    exit 1
fi

echo -e "${GREEN}找到 ${#ROSBAG_FILES[@]} 个rosbag文件${NC}"

# 主循环 - 对每个数据集运行多次
for ((i=0; i<${#ROSBAG_FILES[@]}; i++)); do
    ROSBAG="${ROSBAG_FILES[$i]}"
    BAG_NAME=$(basename "$ROSBAG" .bag)
    DATASET_DIR="$RESULTS_DIR/$BAG_NAME"
    
    echo -e "\n${YELLOW}=== 处理数据集: $BAG_NAME (${i+1}/${#ROSBAG_FILES[@]}) ===${NC}"
    
    # 为当前数据集创建目录
    mkdir -p "$DATASET_DIR"
    
    # 对每个数据集运行多次
    for run in $(seq 1 $RUNS_PER_DATASET); do
        RUN_DIR="$DATASET_DIR/run$run"
        mkdir -p "$RUN_DIR"
        LOG_FILE="$RUN_DIR/run.log"
        EVAL_FILE="$RUN_DIR/evaluation.txt"
        
        echo -e "${GREEN}开始运行 $run/$RUNS_PER_DATASET: $BAG_NAME${NC}"
        echo "运行日志: $LOG_FILE"
        
        # 启动ROS核心
        roscore > /dev/null 2>&1 &
        ROSCORE_PID=$!
        source "$PROJECT_DIR/devel/setup.bash"
        # 等待ROS核心启动
        sleep 3
        
        # 启动算法
        roslaunch lvi_sam $LAUNCH_FILE > "$RUN_DIR/algorithm.log" 2>&1 &
        ALGORITHM_PID=$!
        
        # 等待算法初始化
        echo "等待算法初始化..."
        sleep 5
        
        # 播放rosbag
        echo "开始播放rosbag: $ROSBAG"
        rosbag play "$ROSBAG" > "$RUN_DIR/rosbag.log" 2>&1
        
        # rosbag播放完成后等待10秒
        echo "Rosbag播放完成，等待1秒..."
        sleep 1
        
        # 终止所有算法相关进程
        echo "正在终止算法进程..."
        # 首先尝试优雅地终止进程
        for pid in $(pgrep -f "lvi_sam"); do
            echo "正在终止进程: $pid"
            kill $pid 2>/dev/null
        done
        
        # 等待3秒让进程有机会优雅退出
        sleep 1
        
        # 如果进程仍然存在，强制终止
        for pid in $(pgrep -f "lvi_sam"); do
            echo "强制终止进程: $pid"
            kill -9 $pid 2>/dev/null
        done
        
        # 确保所有相关进程都被终止
        pkill -9 -f "/lvi_sam_klt_visual_feature"
        pkill -9 -f "/lvi_sam_robot_state_publisher"
        pkill -9 -f "/lvi_sam_trans2mono8"
        pkill -9 -f "/lvi_sam_visual_feature"
        pkill -9 -f "/lvi_sam_klt_visual_feature"
        pkill -9 -f "/lvi_sam_visual_odometry"
        pkill -9 -f "/record"
        pkill -9 -f "lvi_sam_imuPreintegration"
        pkill -9 -f "lvi_sam_imageProjection"
        pkill -9 -f "lvi_sam_featureExtraction"
        pkill -9 -f "lvi_sam_mapOptmization"
        
        # 终止roscore
        killall -9 roscore rosmaster rosout 2>/dev/null
        
        # 等待所有进程完全结束
        wait $ALGORITHM_PID 2>/dev/null || true
        wait $ROSCORE_PID 2>/dev/null || true
        
        echo "算法进程已终止"
        
        echo "Rosbag播放完成，正在等待数据记录完成..."
        sleep 2
                
        # 查找最新的记录文件
        RECORD_FILE=$(find "$ROOT_DIR/records" -name "global_traj*.bag" -type f -printf "%T@ %p\n" | sort -nr | head -n 1 | awk '{print $2}')
        
        if [ -z "$RECORD_FILE" ]; then
            echo -e "${RED}错误: 在 $ROOT_DIR/records 目录下未找到记录文件!${NC}"
            echo "运行 $run 失败" >> "$LOG_FILE"
            continue
        fi
        
        echo "找到记录文件: $RECORD_FILE"
        
        # 复制记录文件到结果目录
        cp "$RECORD_FILE" "$RUN_DIR/global_traj.bag"
        cp "$GT_DIR/$BAG_NAME.txt" "$RUN_DIR/$BAG_NAME.txt"
        cp "$EVAL_DIR/eachEVO.sh" "$RUN_DIR/eachEVO.sh"
        chmod +x "$RUN_DIR/eachEVO.sh"

        # 运行评估脚本
        echo "开始评估..."
        cd "$RUN_DIR" || {
            echo -e "${RED}错误: 无法切换到目录 '$RUN_DIR'${NC}"
            echo "运行 $run 失败" >> "$LOG_FILE"
            continue
        }

        # # 检查评估脚本是否存在
        # if [ ! -f "$BAG_NAME.sh" ]; then
        #     echo -e "${RED}错误: 评估脚本 '$BAG_NAME.sh' 不存在${NC}"
        #     echo "运行 $run 失败" >> "$LOG_FILE"
        #     cd - > /dev/null
        #     continue
        # fi

        # 执行评估脚本
        ./"eachEVO.sh" "$BAG_NAME.txt" > "$EVAL_FILE" 2>&1
        EVAL_EXIT_CODE=$?

        # 返回原目录
        cd - > /dev/null

        # 检查评估脚本执行结果
        if [ $EVAL_EXIT_CODE -ne 0 ]; then
            echo -e "${RED}评估脚本执行失败${NC}"
            echo "评估脚本执行失败" >> "$LOG_FILE"
            continue
        fi
        
        # 提取RMSE结果
        RMSE=$(grep -i "rmse" "$EVAL_FILE" | tail -n 1)
        if [ -z "$RMSE" ]; then
            RMSE="未找到RMSE结果"
        fi
        
        # 记录结果
        echo "评估结果: $RMSE"
        echo "评估结果: $RMSE" >> "$LOG_FILE"
        
        echo -e "${GREEN}运行 $run/$RUNS_PER_DATASET 完成${NC}"
    done
    
    # 汇总所有运行的结果
    SUMMARY_FILE="$DATASET_DIR/summary.txt"
    echo "数据集: $BAG_NAME" > "$SUMMARY_FILE"
    echo "运行次数: $RUNS_PER_DATASET" >> "$SUMMARY_FILE"
    echo "-------------------------" >> "$SUMMARY_FILE"
    
    for run in $(seq 1 $RUNS_PER_DATASET); do
        RUN_EVAL_FILE="$DATASET_DIR/run$run/evaluation.txt"
        RUN_RMSE=$(grep -i "rmse" "$RUN_EVAL_FILE" | tail -n 1)
        echo "运行 $run: $RUN_RMSE" >> "$SUMMARY_FILE"
    done
    
    # 计算平均RMSE
    echo "-------------------------" >> "$SUMMARY_FILE"
    average_rmse=$(calculate_average "${rmse_values[@]}")
    echo "平均RMSE: $average_rmse" >> "$SUMMARY_FILE"
    
    echo -e "${GREEN}数据集 $BAG_NAME 处理完成${NC}"
    echo -e "${YELLOW}平均RMSE: $average_rmse${NC}"
done

echo -e "\n${GREEN}=== 所有数据集处理完成 ===${NC}"
echo "结果保存在: $RESULTS_DIR"    