#!/bin/bash

# PyTorch-RS 繼續訓練腳本
# 從已保存的檢查點繼續訓練

set -e

# 用法檢查
if [ "$#" -lt 1 ]; then
    echo "用法: $0 <checkpoint_path> [additional_epochs] [new_lr] [new_optimizer]"
    echo ""
    echo "例子:"
    echo "  $0 models/model_20250829_210000_final.json                    # 繼續訓練 10 輪"
    echo "  $0 models/model_20250829_210000_final.json 20                 # 繼續訓練 20 輪"
    echo "  $0 models/model_20250829_210000_final.json 20 0.005           # 改變學習率"
    echo "  $0 models/model_20250829_210000_final.json 20 0.001 adam      # 改變學習率和優化器"
    echo ""
    echo "可用的模型檢查點:"
    if [ -d models ]; then
        ls -1 models/*.json 2>/dev/null | head -10 || echo "  (沒有找到模型文件)"
    else
        echo "  (models 目錄不存在)"
    fi
    exit 1
fi

CHECKPOINT_PATH="$1"
ADDITIONAL_EPOCHS="${2:-10}"
NEW_LR="${3:-0.01}"
NEW_OPTIMIZER="${4:-sgd}"

# 檢查檢查點文件是否存在
if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "錯誤: 檢查點文件 $CHECKPOINT_PATH 不存在"
    echo ""
    echo "可用的檢查點:"
    ls -1 models/*.json 2>/dev/null | head -5 || echo "  (沒有找到檢查點文件)"
    exit 1
fi

echo "=== PyTorch-RS 繼續訓練 ==="
echo "檢查點: $CHECKPOINT_PATH"
echo "追加訓練輪數: $ADDITIONAL_EPOCHS"
echo "新學習率: $NEW_LR"
echo "新優化器: $NEW_OPTIMIZER"
echo

# 創建結果目錄
mkdir -p results
mkdir -p models

# 編譯程序
echo "→ 編譯程序..."
cargo build --release

# 繼續訓練
echo "→ 從檢查點繼續訓練..."
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULT_FILE="results/continue_$TIMESTAMP.txt"
MODEL_PREFIX="models/continued_$TIMESTAMP"

cargo run --release -- \
    --load-model "$CHECKPOINT_PATH" \
    --epochs "$ADDITIONAL_EPOCHS" \
    --learning-rate "$NEW_LR" \
    --optimizer "$NEW_OPTIMIZER" \
    --save-model "$MODEL_PREFIX" \
    --save-freq 5 \
    --batch-size 32 \
    --hidden1 128 \
    --hidden2 64 \
    --val-freq 2 \
    --verbose > "$RESULT_FILE" 2>&1

echo "→ 訓練完成"
echo "→ 訓練結果:"
tail -n 10 "$RESULT_FILE"

# 提取準確度
ACCURACY=$(grep "Test.*Accuracy" "$RESULT_FILE" | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo ""
echo "→ 最終測試準確度: ${ACCURACY}%"

# 保存訓練記錄
echo "$(date): 從 $CHECKPOINT_PATH 繼續訓練 - Epochs=$ADDITIONAL_EPOCHS LR=$NEW_LR OPT=$NEW_OPTIMIZER Accuracy=${ACCURACY}%" >> results/continue_history.txt

# 與原始模型比較（如果可能的話）
if grep -q "前次準確度" "$RESULT_FILE"; then
    PREV_ACCURACY=$(grep "前次準確度" "$RESULT_FILE" | sed -n 's/.*前次準確度: \([0-9.]*\)%.*/\1/p')
    echo "→ 原始準確度: ${PREV_ACCURACY}%"
    
    if awk -v a="$ACCURACY" -v b="$PREV_ACCURACY" 'BEGIN {exit !(a > b)}'; then
        IMPROVEMENT=$(awk -v a="$ACCURACY" -v b="$PREV_ACCURACY" 'BEGIN {printf "%.2f", a - b}')
        echo "✅ 準確度提升了 ${IMPROVEMENT}%！"
    elif awk -v a="$ACCURACY" -v b="$PREV_ACCURACY" 'BEGIN {exit !(a == b)}'; then
        echo "📊 準確度保持不變"
    else
        DECLINE=$(awk -v a="$PREV_ACCURACY" -v b="$ACCURACY" 'BEGIN {printf "%.2f", a - b}')
        echo "📉 準確度下降了 ${DECLINE}%"
    fi
fi

echo ""
echo "=== 繼續訓練完成 ==="
echo "結果文件: $RESULT_FILE"
echo "新模型檢查點: ${MODEL_PREFIX}_final.json"
echo "純模型權重: ${MODEL_PREFIX}_model.json"
echo "繼續訓練歷史: results/continue_history.txt"
echo ""
echo "提示: 可以用以下命令再次繼續訓練:"
echo "  $0 ${MODEL_PREFIX}_final.json 20 0.005"