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
MNIST_URL_BASE="https://raw.githubusercontent.com/fgnt/mnist/master/"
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
cd ..


echo -e "${GREEN}✓${NC} MNIST 數據集準備完成"
echo

# 步驟 2: 編譯程序
echo -e "${BLUE}=== 步驟 2: 編譯程序 ===${NC}"
echo -e "${YELLOW}→${NC} 正在編譯 Rust 程序..."

if cargo build --release; then
    echo -e "${GREEN}✓${NC} 編譯成功"
else
    echo -e "${RED}✗${NC} 編譯失敗"
    exit 1
fi
echo

# 步驟 3: 執行訓練和測試
echo -e "${BLUE}=== 步驟 3: 執行訓練和測試 ===${NC}"
echo -e "${YELLOW}→${NC} 開始訓練模型..."

# 執行程序並捕獲輸出
if cargo run --release -- --epochs "$EPOCHS" --learning-rate "$LEARNING_RATE" --batch-size "$BATCH_SIZE" --optimizer "$OPTIMIZER" --hidden1 "$HIDDEN1" --hidden2 "$HIDDEN2" --val-freq "$VAL_FREQ" --verbose > "$RESULT_FILE" 2>&1; then
    echo -e "${GREEN}✓${NC} 訓練完成"
else
    echo -e "${RED}✗${NC} 訓練失敗"
    echo "錯誤日誌:"
    cat "$RESULT_FILE"
    exit 1
fi

# 顯示訓練結果
echo -e "${YELLOW}→${NC} 訓練結果:"
tail -n 10 "$RESULT_FILE"
echo

# 步驟 4: 解析結果並比較
echo -e "${BLUE}=== 步驟 4: 結果分析和比較 ===${NC}"

# 從輸出中提取最終測試準確度
FINAL_ACCURACY=$(grep "Test.*Accuracy" "$RESULT_FILE" | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
FINAL_LOSS=$(grep "Test.*Loss" "$RESULT_FILE" | tail -n 1 | sed -n 's/.*Loss = \([0-9.]*\).*/\1/p')

if [ -z "$FINAL_ACCURACY" ]; then
    echo -e "${RED}✗${NC} 無法解析測試結果"
    exit 1
fi

echo -e "${YELLOW}當前結果:${NC}"
echo "  測試準確度: ${FINAL_ACCURACY}%"
echo "  測試損失: ${FINAL_LOSS}"

# 保存當前結果摘要
{
    echo "時間: $(date)"
    echo "參數: E=$EPOCHS LR=$LEARNING_RATE BS=$BATCH_SIZE OPT=$OPTIMIZER H1=$HIDDEN1 H2=$HIDDEN2 VF=$VAL_FREQ"
    echo "測試準確度: ${FINAL_ACCURACY}%"
    echo "測試損失: ${FINAL_LOSS}"
    echo "詳細結果文件: $RESULT_FILE"
    echo "---"
} >> "$RESULTS_DIR/history.txt"

# 與上次結果比較
if [ -f "$LATEST_RESULT" ]; then
    PREV_ACCURACY=$(grep "測試準確度" "$LATEST_RESULT" | sed -n 's/測試準確度: \([0-9.]*\)%.*/\1/p')
    
    if [ ! -z "$PREV_ACCURACY" ]; then
        echo -e "${YELLOW}上次結果:${NC}"
        cat "$LATEST_RESULT"
        echo
        
        # 比較準確度 (使用 awk 進行浮點數比較)
        IMPROVEMENT=$(awk "BEGIN {printf \"%.2f\", $FINAL_ACCURACY - $PREV_ACCURACY}")
        
        if awk "BEGIN {exit !($FINAL_ACCURACY > $PREV_ACCURACY)}"; then
            echo -e "${GREEN}🎉 結果有進步! 準確度提升了 ${IMPROVEMENT}%${NC}"
        elif awk "BEGIN {exit !($FINAL_ACCURACY == $PREV_ACCURACY)}"; then
            echo -e "${YELLOW}📊 結果相同，準確度沒有變化${NC}"
        else
            echo -e "${RED}📉 結果退步了，準確度下降了 ${IMPROVEMENT#-}%${NC}"
        fi
    fi
else
    echo -e "${BLUE}ℹ️  這是第一次運行，沒有歷史結果可比較${NC}"
fi

# 更新最新結果
{
    echo "時間: $(date)"
    echo "測試準確度: ${FINAL_ACCURACY}%"
    echo "測試損失: ${FINAL_LOSS}"
} > "$LATEST_RESULT"

echo
echo -e "${BLUE}=== 測試完成 ===${NC}"
echo "結束時間: $(date)"
echo "結果文件: $RESULT_FILE"
echo "歷史記錄: $RESULTS_DIR/history.txt"

echo -e "${GREEN}✅ 所有步驟完成!${NC}"
