#!/bin/bash

# 算法测试与评估自动化脚本
# 使用方法: ./run_evaluation.sh [-d 数据集目录] [-r 运行次数] [-o 输出目录]

# 默认参数
DATASETS_DIR="$HOME/datasets"  # 数据集存放目录
RESULTS_DIR="$HOME/results"    # 结果存放目录
RUNS_PER_DATASET=3             # 每个数据集运行次数
LAUNCH_FILE="common_pub.launch" # ROS启动文件
EVAL_SCRIPT="evo_door02.sh"    # Evo评估脚本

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
        
        # 等待ROS核心启动
        sleep 3
        
        # 启动算法
        roslaunch $LAUNCH_FILE > "$RUN_DIR/algorithm.log" 2>&1 &
        ALGORITHM_PID=$!
        
        # 等待算法初始化
        echo "等待算法初始化..."
        sleep 5
        
        # 播放rosbag
        echo "开始播放rosbag: $ROSBAG"
        rosbag play "$ROSBAG" > "$RUN_DIR/rosbag.log" 2>&1
        
        # 等待所有进程完成
        wait $ALGORITHM_PID 2>/dev/null
        
        # 停止ROS核心
        kill $ROSCORE_PID 2>/dev/null
        wait $ROSCORE_PID 2>/dev/null
        
        echo "Rosbag播放完成，正在等待数据记录完成..."
        sleep 2
        
        # 查找最新的记录文件
        RECORD_FILE=$(find "$DATASETS_DIR" -name "record*.bag" -type f -printf "%T@ %p\n" | sort -nr | head -n 1 | awk '{print $2}')
        
        if [ -z "$RECORD_FILE" ]; then
            echo -e "${RED}错误: 未找到记录文件!${NC}"
            echo "运行 $run 失败" >> "$LOG_FILE"
            continue
        fi
        
        echo "找到记录文件: $RECORD_FILE"
        
        # 复制记录文件到结果目录
        cp "$RECORD_FILE" "$RUN_DIR/record.bag"
        
        # 运行评估脚本
        echo "开始评估..."
        $EVAL_SCRIPT "$RUN_DIR/record.bag" > "$EVAL_FILE" 2>&1
        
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
    echo "平均RMSE: TODO (需要解析评估结果)" >> "$SUMMARY_FILE"
    
    echo -e "${GREEN}数据集 $BAG_NAME 处理完成${NC}"
done

echo -e "\n${GREEN}=== 所有数据集处理完成 ===${NC}"
echo "结果保存在: $RESULTS_DIR"    