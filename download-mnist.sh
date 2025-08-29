#!/bin/bash

# PyTorch-RS 自動化測試腳本
# 功能: 1. 下載MNIST數據集 2. 訓練模型 3. 測試結果 4. 比較歷史結果
#
# 用法: ./test.sh [epochs] [learning_rate] [batch_size] [optimizer] [hidden1] [hidden2] [val_freq]
# 例如: ./test.sh 100 0.001 64 adam 256 128 5
#       ./test.sh 20 0.01 32 sgd 128 64 2

set -e  # 出現錯誤時停止執行

# 默認參數
DEFAULT_EPOCHS=50
DEFAULT_LR=0.01
DEFAULT_BATCH_SIZE=32
DEFAULT_OPTIMIZER="sgd"
DEFAULT_HIDDEN1=128
DEFAULT_HIDDEN2=64
DEFAULT_VAL_FREQ=2

# 解析命令行參數
EPOCHS=${1:-$DEFAULT_EPOCHS}
LEARNING_RATE=${2:-$DEFAULT_LR}
BATCH_SIZE=${3:-$DEFAULT_BATCH_SIZE}
OPTIMIZER=${4:-$DEFAULT_OPTIMIZER}
HIDDEN1=${5:-$DEFAULT_HIDDEN1}
HIDDEN2=${6:-$DEFAULT_HIDDEN2}
VAL_FREQ=${7:-$DEFAULT_VAL_FREQ}

# 顏色輸出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 配置
#MNIST_URL_BASE="http://yann.lecun.com/exdb/mnist"
#MNIST_URL_BASE="https://raw.githubusercontent.com/fgnt/mnist/master/"
MNIST_URL_BASE="https://raw.githubusercontent.com/marc47marc47/mnist/master/"
DATA_DIR="data"
RESULTS_DIR="results"
CURRENT_TIME=$(date +"%Y%m%d_%H%M%S")
RESULT_FILE="$RESULTS_DIR/result_$CURRENT_TIME.txt"
LATEST_RESULT="$RESULTS_DIR/latest_result.txt"

echo -e "${BLUE}=== PyTorch-RS 自動化測試腳本 ===${NC}"
echo "開始時間: $(date)"
echo -e "${YELLOW}參數配置:${NC}"
echo "  Epochs: $EPOCHS"
echo "  Learning Rate: $LEARNING_RATE"  
echo "  Batch Size: $BATCH_SIZE"
echo "  Optimizer: $OPTIMIZER"
echo "  Hidden Layer 1: $HIDDEN1"
echo "  Hidden Layer 2: $HIDDEN2"
echo "  Validation Frequency: $VAL_FREQ"
echo

# 創建必要目錄
mkdir -p $DATA_DIR
mkdir -p $RESULTS_DIR

# 函數: 下載文件
download_file() {
    local url=$1
    local filename=$2
    local filepath="$DATA_DIR/$filename"
    
    if [ -f "$filepath" ]; then
        echo -e "${GREEN}✓${NC} $filename 已存在，跳過下載"
    else
        echo -e "${YELLOW}→${NC} 正在下載 $filename..."
        if command -v curl >/dev/null 2>&1; then
            curl -L "$url/$filename" -o "$filepath" #--progress-bar
        elif command -v wget >/dev/null 2>&1; then
            wget -q --show-progress "$url/$filename" -O "$filepath"
        else
            echo -e "${RED}✗${NC} 錯誤: 需要 curl 或 wget 來下載文件"
            exit 1
        fi
        
        if [ $? -eq 0 ]; then
            echo -e "${GREEN}✓${NC} $filename 下載完成"
        else
            echo -e "${RED}✗${NC} $filename 下載失敗"
            exit 1
        fi
    fi
}

# 步驟 1: 下載 MNIST 數據集
echo -e "${BLUE}=== 步驟 1: 下載 MNIST 數據集 ===${NC}"

# MNIST 數據集文件列表
FILES=(
    "train-images-idx3-ubyte.gz"
    "train-labels-idx1-ubyte.gz"
    "t10k-images-idx3-ubyte.gz"
    "t10k-labels-idx1-ubyte.gz"
)

for file in "${FILES[@]}"; do
    download_file "$MNIST_URL_BASE" "$file"
done

# 解壓文件
echo -e "${YELLOW}→${NC} 解壓數據文件..."
cd $DATA_DIR
for file in *.gz; do
    if [ -f "$file" ]; then
        base_name=$(basename "$file" .gz)
        if [ ! -f "$base_name" ]; then
            gunzip -k "$file"
            echo -e "${GREEN}✓${NC} 解壓 $file"
        else
            echo -e "${GREEN}✓${NC} $base_name 已存在"
        fi
    fi
done
rm -f t*-ubyte.gz
cd ..


echo -e "${GREEN}✓${NC} MNIST 數據集準備完成"
echo

