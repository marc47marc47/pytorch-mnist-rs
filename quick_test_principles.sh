#!/bin/bash

# PyTorch-RS 快速訓練原理驗證腳本
# 簡化版本，快速驗證主要訓練原理

echo "=== PyTorch-RS 快速訓練原理驗證 ==="
echo "運行快速實驗來驗證神經網路訓練原理..."
echo

# 創建結果目錄
mkdir -p quick_test_results

# 快速實驗 1: 學習率比較 (3 epochs)
echo ">>> 實驗 1: 學習率比較 (快速版)"

echo "測試適中學習率 (0.01)..."
./run_test.sh 3 0.01 32 sgd 128 64 1 > quick_test_results/normal_lr.txt 2>&1
NORMAL_LR_ACC=$(grep "Test.*Accuracy" quick_test_results/normal_lr.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')

echo "測試高學習率 (0.1)..."
./run_test.sh 3 0.1 32 sgd 128 64 1 > quick_test_results/high_lr.txt 2>&1
HIGH_LR_ACC=$(grep "Test.*Accuracy" quick_test_results/high_lr.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')

echo "學習率實驗結果:"
echo "  適中學習率 (0.01): ${NORMAL_LR_ACC}%"
echo "  高學習率 (0.1):    ${HIGH_LR_ACC}%"

# 快速實驗 2: SGD vs Adam (5 epochs)
echo ""
echo ">>> 實驗 2: SGD vs Adam 比較 (快速版)"

echo "測試 SGD..."
./run_test.sh 5 0.01 32 sgd 128 64 1 > quick_test_results/sgd.txt 2>&1
SGD_ACC=$(grep "Test.*Accuracy" quick_test_results/sgd.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')

echo "測試 Adam..."
./run_test.sh 5 0.001 32 adam 128 64 1 > quick_test_results/adam.txt 2>&1
ADAM_ACC=$(grep "Test.*Accuracy" quick_test_results/adam.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')

echo "優化器實驗結果:"
echo "  SGD:  ${SGD_ACC}%"
echo "  Adam: ${ADAM_ACC}%"

# 快速實驗 3: 網絡大小比較
echo ""
echo ">>> 實驗 3: 網絡大小比較 (快速版)"

echo "測試小網絡 (64,32)..."
./run_test.sh 4 0.01 32 sgd 64 32 1 > quick_test_results/small_net.txt 2>&1
SMALL_ACC=$(grep "Test.*Accuracy" quick_test_results/small_net.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')

echo "測試大網絡 (256,128)..."
./run_test.sh 4 0.01 32 sgd 256 128 1 > quick_test_results/large_net.txt 2>&1
LARGE_ACC=$(grep "Test.*Accuracy" quick_test_results/large_net.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')

echo "網絡大小實驗結果:"
echo "  小網絡 (64,32):   ${SMALL_ACC}%"
echo "  大網絡 (256,128): ${LARGE_ACC}%"

# 總結
echo ""
echo "=== 快速驗證總結 ==="
echo ""
echo "主要發現:"
echo "1. 學習率影響:"
echo "   適中學習率 (0.01): ${NORMAL_LR_ACC}%"
echo "   高學習率 (0.1):    ${HIGH_LR_ACC}%"
if awk -v a="$NORMAL_LR_ACC" -v b="$HIGH_LR_ACC" 'BEGIN {exit !(a > b)}'; then
    echo "   → 適中學習率表現更好 ✓"
else
    echo "   → 高學習率表現意外地更好"
fi
echo ""
echo "2. 優化器比較:"
echo "   SGD:  ${SGD_ACC}%"
echo "   Adam: ${ADAM_ACC}%"
if awk -v a="$ADAM_ACC" -v b="$SGD_ACC" 'BEGIN {exit !(a > b)}'; then
    echo "   → Adam 收斂更快 ✓"
else
    echo "   → SGD 在這次測試中表現更好"
fi
echo ""
echo "3. 網絡容量:"
echo "   小網絡 (64,32):   ${SMALL_ACC}%"
echo "   大網絡 (256,128): ${LARGE_ACC}%"
if awk -v a="$LARGE_ACC" -v b="$SMALL_ACC" 'BEGIN {exit !(a > b)}'; then
    echo "   → 大網絡學習能力更強 ✓"
else
    echo "   → 小網絡在這次測試中表現更好（可能需要更多訓練）"
fi

# 生成快速報告
{
    echo "PyTorch-RS 快速訓練原理驗證報告"
    echo "生成時間: $(date)"
    echo "========================================"
    echo ""
    echo "快速驗證結果:"
    echo ""
    echo "學習率比較:"
    echo "  適中學習率 (0.01): ${NORMAL_LR_ACC}%"
    echo "  高學習率 (0.1):    ${HIGH_LR_ACC}%"
    echo ""
    echo "優化器比較:"
    echo "  SGD:  ${SGD_ACC}%"
    echo "  Adam: ${ADAM_ACC}%"
    echo ""
    echo "網絡容量比較:"
    echo "  小網絡 (64,32):   ${SMALL_ACC}%"
    echo "  大網絡 (256,128): ${LARGE_ACC}%"
    echo ""
    echo "注意: 這是快速測試結果，完整的訓練原理驗證請運行 ./test_principles.sh"
    echo "詳細原理說明請參閱 TEST.md 文檔"
} > quick_test_results/quick_report.txt

echo ""
echo "快速驗證完成！"
echo "詳細報告: quick_test_results/quick_report.txt"
echo "完整原理說明: TEST.md"
echo "完整實驗腳本: ./test_principles.sh"