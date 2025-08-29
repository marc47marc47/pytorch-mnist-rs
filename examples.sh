#!/bin/bash

# PyTorch-RS 參數調優示例腳本
# 展示不同參數組合對訓練效果的影響

echo "=== PyTorch-RS 參數調優示例 ==="
echo

# 示例 1: 基線測試 - 默認參數
echo ">>> 示例 1: 基線測試（默認參數）"
echo "參數: epochs=10, lr=0.01, batch_size=32, optimizer=sgd, hidden=[128,64]"
./run_test.sh 10 0.01 32 sgd 128 64 2
echo "----------------------------------------"
sleep 2

# 示例 2: 使用 Adam 優化器
echo ">>> 示例 2: 使用 Adam 優化器"
echo "參數: epochs=10, lr=0.001, batch_size=32, optimizer=adam, hidden=[128,64]"
./run_test.sh 10 0.001 32 adam 128 64 2
echo "----------------------------------------"
sleep 2

# 示例 3: 增加網絡容量
echo ">>> 示例 3: 增加網絡容量"
echo "參數: epochs=10, lr=0.01, batch_size=32, optimizer=sgd, hidden=[256,128]"
./run_test.sh 10 0.01 32 sgd 256 128 2
echo "----------------------------------------"
sleep 2

# 示例 4: 調整批次大小
echo ">>> 示例 4: 調整批次大小"
echo "參數: epochs=10, lr=0.005, batch_size=64, optimizer=sgd, hidden=[128,64]"
./run_test.sh 10 0.005 64 sgd 128 64 2
echo "----------------------------------------"
sleep 2

# 示例 5: Adam + 大網絡 + 小批次
echo ">>> 示例 5: Adam + 大網絡 + 小批次"
echo "參數: epochs=10, lr=0.0005, batch_size=16, optimizer=adam, hidden=[512,256]"
./run_test.sh 10 0.0005 16 adam 512 256 2
echo "----------------------------------------"
sleep 2

# 總結
echo "=== 參數調優測試完成 ==="
echo "查看 results/history.txt 來比較不同參數組合的效果"
echo "最佳配置通常需要多次實驗來確定"