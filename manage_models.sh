#!/bin/bash

# PyTorch-RS 模型管理腳本
# 列出、比較和管理已保存的模型

set -e

# 函數：顯示幫助
show_help() {
    echo "PyTorch-RS 模型管理工具"
    echo ""
    echo "用法: $0 <command> [options]"
    echo ""
    echo "命令:"
    echo "  list                     - 列出所有已保存的模型"
    echo "  info <model_path>        - 顯示模型詳細信息"
    echo "  compare <model1> <model2> - 比較兩個模型"
    echo "  best                     - 找出最佳準確度的模型"
    echo "  clean [days]             - 清理 N 天前的模型 (默認 7 天)"
    echo "  test <model_path>        - 測試指定模型"
    echo ""
    echo "例子:"
    echo "  $0 list"
    echo "  $0 info models/model_20250829_210000_final.json"
    echo "  $0 compare models/model1_final.json models/model2_final.json"
    echo "  $0 best"
    echo "  $0 clean 3"
    echo "  $0 test models/best_model_final.json"
}

# 函數：列出所有模型
list_models() {
    echo "=== 已保存的模型 ==="
    echo ""
    
    if [ ! -d "models" ] || [ -z "$(ls -A models 2>/dev/null)" ]; then
        echo "沒有找到已保存的模型"
        return 0
    fi
    
    echo "檢查點文件 (包含訓練信息):"
    ls -la models/*final.json 2>/dev/null | while read -r line; do
        file=$(echo "$line" | awk '{print $9}')
        if [ -f "$file" ]; then
            size=$(echo "$line" | awk '{print $5}')
            date=$(echo "$line" | awk '{print $6, $7, $8}')
            echo "  $(basename "$file") - $size bytes - $date"
        fi
    done || echo "  (沒有檢查點文件)"
    
    echo ""
    echo "純模型文件 (僅權重):"
    ls -la models/*model.json 2>/dev/null | while read -r line; do
        file=$(echo "$line" | awk '{print $9}')
        if [ -f "$file" ]; then
            size=$(echo "$line" | awk '{print $5}')
            date=$(echo "$line" | awk '{print $6, $7, $8}')
            echo "  $(basename "$file") - $size bytes - $date"
        fi
    done || echo "  (沒有純模型文件)"
    
    echo ""
    echo "中間檢查點:"
    ls -la models/*epoch_*.json 2>/dev/null | tail -5 | while read -r line; do
        file=$(echo "$line" | awk '{print $9}')
        if [ -f "$file" ]; then
            size=$(echo "$line" | awk '{print $5}')
            date=$(echo "$line" | awk '{print $6, $7, $8}')
            echo "  $(basename "$file") - $size bytes - $date"
        fi
    done || echo "  (沒有中間檢查點)"
}

# 函數：顯示模型信息
show_model_info() {
    local model_path="$1"
    
    if [ ! -f "$model_path" ]; then
        echo "錯誤: 模型文件 $model_path 不存在"
        return 1
    fi
    
    echo "=== 模型信息: $(basename "$model_path") ==="
    echo ""
    echo "文件路徑: $model_path"
    echo "文件大小: $(wc -c < "$model_path") bytes"
    echo "修改時間: $(stat -c %y "$model_path" 2>/dev/null || stat -f %Sm "$model_path" 2>/dev/null || echo "未知")"
    echo ""
    
    # 嘗試從 JSON 中提取信息
    if command -v jq >/dev/null 2>&1; then
        if jq -e .epoch "$model_path" >/dev/null 2>&1; then
            echo "訓練信息:"
            echo "  Epoch: $(jq -r .epoch "$model_path")"
            echo "  損失: $(jq -r .loss "$model_path")"
            echo "  準確度: $(jq -r '.accuracy * 100' "$model_path")%"
            echo "  時間戳: $(jq -r .timestamp "$model_path")"
        else
            echo "這是一個純模型文件 (僅包含權重)"
        fi
    else
        echo "安裝 jq 來顯示詳細的 JSON 信息"
        echo "模型類型: $(if grep -q '"epoch"' "$model_path"; then echo "檢查點 (含訓練信息)"; else echo "純模型 (僅權重)"; fi)"
    fi
}

# 函數：比較兩個模型
compare_models() {
    local model1="$1"
    local model2="$2"
    
    if [ ! -f "$model1" ] || [ ! -f "$model2" ]; then
        echo "錯誤: 一個或兩個模型文件不存在"
        return 1
    fi
    
    echo "=== 模型比較 ==="
    echo ""
    echo "模型 1: $(basename "$model1")"
    echo "模型 2: $(basename "$model2")"
    echo ""
    
    if command -v jq >/dev/null 2>&1; then
        if jq -e .epoch "$model1" >/dev/null 2>&1 && jq -e .epoch "$model2" >/dev/null 2>&1; then
            acc1=$(jq -r '.accuracy * 100' "$model1")
            acc2=$(jq -r '.accuracy * 100' "$model2")
            loss1=$(jq -r .loss "$model1")
            loss2=$(jq -r .loss "$model2")
            epoch1=$(jq -r .epoch "$model1")
            epoch2=$(jq -r .epoch "$model2")
            
            echo "               模型 1        模型 2        差異"
            echo "準確度:        ${acc1}%       ${acc2}%       $(awk "BEGIN {printf \"%.2f%%\", $acc2 - $acc1}")"
            echo "損失:          ${loss1}      ${loss2}      $(awk "BEGIN {printf \"%.4f\", $loss2 - $loss1}")"
            echo "訓練輪數:      ${epoch1}         ${epoch2}         $(awk "BEGIN {printf \"%d\", $epoch2 - $epoch1}")"
            echo ""
            
            if awk "BEGIN {exit !($acc2 > $acc1)}"; then
                echo "✅ 模型 2 準確度更高"
            elif awk "BEGIN {exit !($acc1 > $acc2)}"; then
                echo "✅ 模型 1 準確度更高"
            else
                echo "📊 兩個模型準確度相同"
            fi
        else
            echo "無法比較: 一個或兩個模型不是檢查點文件"
        fi
    else
        echo "安裝 jq 來進行詳細比較"
    fi
}

# 函數：找出最佳模型
find_best_model() {
    echo "=== 尋找最佳模型 ==="
    echo ""
    
    if [ ! -d "models" ] || [ -z "$(ls -A models/*final.json 2>/dev/null)" ]; then
        echo "沒有找到檢查點文件"
        return 0
    fi
    
    best_model=""
    best_accuracy=0
    
    for model in models/*final.json; do
        if [ -f "$model" ] && command -v jq >/dev/null 2>&1; then
            if jq -e .accuracy "$model" >/dev/null 2>&1; then
                accuracy=$(jq -r '.accuracy * 100' "$model")
                if awk "BEGIN {exit !($accuracy > $best_accuracy)}"; then
                    best_accuracy=$accuracy
                    best_model=$model
                fi
            fi
        fi
    done
    
    if [ -n "$best_model" ]; then
        echo "最佳模型: $(basename "$best_model")"
        echo "準確度: ${best_accuracy}%"
        echo "路徑: $best_model"
        echo ""
        show_model_info "$best_model"
    else
        echo "無法確定最佳模型（需要安裝 jq）"
    fi
}

# 函數：清理舊模型
clean_models() {
    local days="${1:-7}"
    
    echo "=== 清理 $days 天前的模型 ==="
    echo ""
    
    if [ ! -d "models" ]; then
        echo "models 目錄不存在"
        return 0
    fi
    
    echo "將要刪除的文件:"
    find models -name "*.json" -type f -mtime +$days -print | while read -r file; do
        echo "  $file ($(stat -c %y "$file" 2>/dev/null || stat -f %Sm "$file" 2>/dev/null))"
    done
    
    file_count=$(find models -name "*.json" -type f -mtime +$days -print | wc -l)
    
    if [ "$file_count" -eq 0 ]; then
        echo "沒有 $days 天前的模型文件"
        return 0
    fi
    
    read -p "確定要刪除這 $file_count 個文件嗎？ (y/N): " confirm
    if [ "$confirm" = "y" ] || [ "$confirm" = "Y" ]; then
        find models -name "*.json" -type f -mtime +$days -delete
        echo "✅ 已刪除 $file_count 個舊模型文件"
    else
        echo "取消清理"
    fi
}

# 函數：測試模型
test_model() {
    local model_path="$1"
    
    if [ ! -f "$model_path" ]; then
        echo "錯誤: 模型文件 $model_path 不存在"
        return 1
    fi
    
    echo "=== 測試模型: $(basename "$model_path") ==="
    echo ""
    
    # 創建測試結果目錄
    mkdir -p test_results
    
    echo "→ 編譯程序..."
    cargo build --release
    
    echo "→ 運行測試 (1 epoch)..."
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    TEST_RESULT="test_results/test_$TIMESTAMP.txt"
    
    cargo run --release -- \
        --load-model "$model_path" \
        --epochs 1 \
        --learning-rate 0.01 \
        --batch-size 32 \
        --val-freq 1 > "$TEST_RESULT" 2>&1
    
    echo "→ 測試結果:"
    tail -n 5 "$TEST_RESULT"
    
    ACCURACY=$(grep "Test.*Accuracy" "$TEST_RESULT" | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
    echo ""
    echo "模型測試準確度: ${ACCURACY}%"
    echo "測試報告: $TEST_RESULT"
}

# 主程序
case "${1:-help}" in
    "list"|"ls")
        list_models
        ;;
    "info")
        if [ -z "$2" ]; then
            echo "錯誤: 請指定模型路徑"
            echo "用法: $0 info <model_path>"
            exit 1
        fi
        show_model_info "$2"
        ;;
    "compare")
        if [ -z "$2" ] || [ -z "$3" ]; then
            echo "錯誤: 請指定兩個模型路徑"
            echo "用法: $0 compare <model1> <model2>"
            exit 1
        fi
        compare_models "$2" "$3"
        ;;
    "best")
        find_best_model
        ;;
    "clean")
        clean_models "$2"
        ;;
    "test")
        if [ -z "$2" ]; then
            echo "錯誤: 請指定模型路徑"
            echo "用法: $0 test <model_path>"
            exit 1
        fi
        test_model "$2"
        ;;
    "help"|"-h"|"--help"|*)
        show_help
        ;;
esac