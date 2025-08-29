#!/bin/bash

# 簡化版自動測試腳本
#
# 用法: ./run_test.sh [epochs] [learning_rate] [batch_size] [optimizer] [hidden1] [hidden2] [val_freq]
# 例如: ./run_test.sh 30 0.005 64 adam 256 128 3
#       ./run_test.sh 10 0.01 32 sgd 128 64 2

set -e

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

echo "=== PyTorch-RS 自動化測試 ==="
echo "開始時間: $(date)"
echo "參數配置:"
echo "  Epochs: $EPOCHS"
echo "  Learning Rate: $LEARNING_RATE"  
echo "  Batch Size: $BATCH_SIZE"
echo "  Optimizer: $OPTIMIZER"
echo "  Hidden1: $HIDDEN1, Hidden2: $HIDDEN2"
echo "  Validation Frequency: $VAL_FREQ"

# 創建結果目錄
mkdir -p results

# 編譯程序
echo "→ 編譯程序..."
cargo build --release

# 執行訓練
echo "→ 開始訓練..."
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULT_FILE="results/result_$TIMESTAMP.txt"
MODEL_PREFIX="models/model_$TIMESTAMP"

cargo run --release -- --epochs "$EPOCHS" --learning-rate "$LEARNING_RATE" --batch-size "$BATCH_SIZE" --optimizer "$OPTIMIZER" --hidden1 "$HIDDEN1" --hidden2 "$HIDDEN2" --val-freq "$VAL_FREQ" --save-model "$MODEL_PREFIX" --save-freq 5 > "$RESULT_FILE" 2>&1

echo "→ 訓練完成"
echo "→ 顯示結果:"
tail -n 5 "$RESULT_FILE"

# 提取準確度
ACCURACY=$(grep "Test.*Accuracy" "$RESULT_FILE" | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo "→ 測試準確度: ${ACCURACY}%"

# 保存結果
echo "$(date): E=$EPOCHS LR=$LEARNING_RATE BS=$BATCH_SIZE OPT=$OPTIMIZER H1=$HIDDEN1 H2=$HIDDEN2 VF=$VAL_FREQ Accuracy=${ACCURACY}%" >> results/history.txt

# 比較歷史結果
if [ -f results/latest.txt ]; then
    PREV_ACCURACY=$(cat results/latest.txt)
    echo "→ 上次結果: $PREV_ACCURACY%"
    
    # 使用 awk 進行浮點數比較
    if awk -v a="$ACCURACY" -v b="$PREV_ACCURACY" 'BEGIN {exit !(a > b)}'; then
        echo "✅ 結果有進步！"
    elif awk -v a="$ACCURACY" -v b="$PREV_ACCURACY" 'BEGIN {exit !(a == b)}'; then
        echo "📊 結果相同"
    else
        echo "📉 結果退步了"
    fi
else
    echo "→ 首次運行"
fi

# 保存最新結果
echo "$ACCURACY" > results/latest.txt

echo "=== 完成 ==="
echo "結果文件: $RESULT_FILE"
echo "模型文件: ${MODEL_PREFIX}_final.json (完整檢查點)"
echo "模型文件: ${MODEL_PREFIX}_model.json (純模型權重)"