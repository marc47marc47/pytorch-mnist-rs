#!/bin/bash

# PyTorch-RS 訓練原理驗證腳本
# 通過不同實驗驗證神經網路訓練的各個原理

echo "=== PyTorch-RS 訓練原理驗證實驗 ==="
echo "本腳本將運行多個實驗來驗證神經網路訓練原理"
echo

# 創建結果目錄
mkdir -p test_results

# 實驗 1: 學習率對收斂的影響
echo ">>> 實驗 1: 學習率對收斂的影響"
echo "測試不同學習率下的訓練效果..."

echo "1.1 過高學習率 (0.5) - 預期：不穩定訓練"
./run_test.sh 10 0.5 32 sgd 128 64 1 > test_results/high_lr.txt 2>&1
HIGH_LR_ACC=$(grep "Test.*Accuracy" test_results/high_lr.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo "結果準確度: ${HIGH_LR_ACC}%"

echo "1.2 適中學習率 (0.01) - 預期：穩定收斂"
./run_test.sh 10 0.01 32 sgd 128 64 1 > test_results/normal_lr.txt 2>&1
NORMAL_LR_ACC=$(grep "Test.*Accuracy" test_results/normal_lr.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo "結果準確度: ${NORMAL_LR_ACC}%"

echo "1.3 過低學習率 (0.0001) - 預期：收斂緩慢"
./run_test.sh 10 0.0001 32 sgd 128 64 1 > test_results/low_lr.txt 2>&1
LOW_LR_ACC=$(grep "Test.*Accuracy" test_results/low_lr.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo "結果準確度: ${LOW_LR_ACC}%"

echo "學習率實驗結論:"
echo "  高學習率 (0.5):    ${HIGH_LR_ACC}%"
echo "  適中學習率 (0.01):  ${NORMAL_LR_ACC}%"
echo "  低學習率 (0.0001): ${LOW_LR_ACC}%"
echo "----------------------------------------"
sleep 2

# 實驗 2: SGD vs Adam 優化器比較
echo ">>> 實驗 2: SGD vs Adam 優化器比較"
echo "比較不同優化器的收斂速度和最終性能..."

echo "2.1 SGD 優化器"
./run_test.sh 15 0.01 32 sgd 128 64 3 > test_results/sgd_opt.txt 2>&1
SGD_ACC=$(grep "Test.*Accuracy" test_results/sgd_opt.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo "SGD 最終準確度: ${SGD_ACC}%"

echo "2.2 Adam 優化器"
./run_test.sh 15 0.001 32 adam 128 64 3 > test_results/adam_opt.txt 2>&1
ADAM_ACC=$(grep "Test.*Accuracy" test_results/adam_opt.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo "Adam 最終準確度: ${ADAM_ACC}%"

echo "優化器實驗結論:"
echo "  SGD:  ${SGD_ACC}%"
echo "  Adam: ${ADAM_ACC}%"
echo "----------------------------------------"
sleep 2

# 實驗 3: 網絡容量對性能的影響
echo ">>> 實驗 3: 網絡容量對性能的影響"
echo "測試不同網絡大小的學習能力..."

echo "3.1 小網絡 (64, 32)"
./run_test.sh 12 0.01 32 sgd 64 32 2 > test_results/small_net.txt 2>&1
SMALL_NET_ACC=$(grep "Test.*Accuracy" test_results/small_net.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo "小網絡準確度: ${SMALL_NET_ACC}%"

echo "3.2 中等網絡 (128, 64)"
./run_test.sh 12 0.01 32 sgd 128 64 2 > test_results/medium_net.txt 2>&1
MEDIUM_NET_ACC=$(grep "Test.*Accuracy" test_results/medium_net.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo "中等網絡準確度: ${MEDIUM_NET_ACC}%"

echo "3.3 大網絡 (256, 128)"
./run_test.sh 12 0.01 32 sgd 256 128 2 > test_results/large_net.txt 2>&1
LARGE_NET_ACC=$(grep "Test.*Accuracy" test_results/large_net.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo "大網絡準確度: ${LARGE_NET_ACC}%"

echo "網絡容量實驗結論:"
echo "  小網絡 (64,32):   ${SMALL_NET_ACC}%"
echo "  中網絡 (128,64):  ${MEDIUM_NET_ACC}%"
echo "  大網絡 (256,128): ${LARGE_NET_ACC}%"
echo "----------------------------------------"
sleep 2

# 實驗 4: 批次大小對訓練的影響
echo ">>> 實驗 4: 批次大小對訓練的影響"
echo "測試不同批次大小的訓練效果..."

echo "4.1 小批次 (16)"
./run_test.sh 10 0.01 16 sgd 128 64 2 > test_results/batch_16.txt 2>&1
BATCH_16_ACC=$(grep "Test.*Accuracy" test_results/batch_16.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo "批次16準確度: ${BATCH_16_ACC}%"

echo "4.2 中批次 (32)"
./run_test.sh 10 0.01 32 sgd 128 64 2 > test_results/batch_32.txt 2>&1
BATCH_32_ACC=$(grep "Test.*Accuracy" test_results/batch_32.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo "批次32準確度: ${BATCH_32_ACC}%"

echo "4.3 大批次 (64)"
./run_test.sh 10 0.01 64 sgd 128 64 2 > test_results/batch_64.txt 2>&1
BATCH_64_ACC=$(grep "Test.*Accuracy" test_results/batch_64.txt | tail -n 1 | sed -n 's/.*Accuracy = \([0-9.]*\)%.*/\1/p')
echo "批次64準確度: ${BATCH_64_ACC}%"

echo "批次大小實驗結論:"
echo "  批次16: ${BATCH_16_ACC}%"
echo "  批次32: ${BATCH_32_ACC}%"
echo "  批次64: ${BATCH_64_ACC}%"
echo "----------------------------------------"

# 總結報告
echo ""
echo "=== 實驗總結報告 ==="
echo "所有實驗完成，結果保存在 test_results/ 目錄中"
echo ""
echo "關鍵發現:"
echo "1. 學習率影響:"
echo "   - 過高學習率可能導致訓練不穩定"
echo "   - 適中學習率通常有最好的效果"
echo "   - 過低學習率收斂緩慢"
echo ""
echo "2. 優化器比較:"
echo "   - SGD: 穩定但可能收斂較慢"
echo "   - Adam: 通常收斂更快，對學習率不敏感"
echo ""
echo "3. 網絡容量:"
echo "   - 更大的網絡通常有更好的表達能力"
echo "   - 但也需要更多的訓練時間"
echo ""
echo "4. 批次大小:"
echo "   - 小批次：更穩定的梯度，但訓練慢"
echo "   - 大批次：訓練快，但可能需要調整其他參數"
echo ""

# 生成詳細報告
{
    echo "PyTorch-RS 訓練原理驗證實驗報告"
    echo "生成時間: $(date)"
    echo "========================================"
    echo ""
    echo "實驗 1 - 學習率影響:"
    echo "  高學習率 (0.5):    ${HIGH_LR_ACC}%"
    echo "  適中學習率 (0.01):  ${NORMAL_LR_ACC}%"
    echo "  低學習率 (0.0001): ${LOW_LR_ACC}%"
    echo ""
    echo "實驗 2 - 優化器比較:"
    echo "  SGD:  ${SGD_ACC}%"
    echo "  Adam: ${ADAM_ACC}%"
    echo ""
    echo "實驗 3 - 網絡容量:"
    echo "  小網絡 (64,32):   ${SMALL_NET_ACC}%"
    echo "  中網絡 (128,64):  ${MEDIUM_NET_ACC}%"
    echo "  大網絡 (256,128): ${LARGE_NET_ACC}%"
    echo ""
    echo "實驗 4 - 批次大小:"
    echo "  批次16: ${BATCH_16_ACC}%"
    echo "  批次32: ${BATCH_32_ACC}%"
    echo "  批次64: ${BATCH_64_ACC}%"
    echo ""
    echo "========================================"
    echo "詳細日誌文件位於 test_results/ 目錄"
} > test_results/experiment_report.txt

echo "實驗報告已生成: test_results/experiment_report.txt"
echo "✅ 所有訓練原理驗證實驗完成！"