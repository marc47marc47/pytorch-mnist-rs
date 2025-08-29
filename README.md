
# PyTorch-RS

簡單的架構仿照 PyTorch 的主要機器學習功能，使用 Rust 實作能學習辨識 0-9 手寫數字的功能。

## 功能特點

- **張量運算**: 實作了基礎的 Tensor 資料結構，支持矩陣運算、加減乘除等操作
- **神經網路層**: 包含 Linear (全連接層)、ReLU、Sigmoid、Softmax 等激活函數
- **損失函數**: 實作 Cross Entropy Loss 和 MSE Loss
- **優化器**: 支持 SGD 和 Adam 優化算法
- **自動微分**: 基礎的反向傳播梯度計算
- **資料集載入**: MNIST 數據集載入功能（含模擬數據）

## 使用方法

### 基本運行
```bash
cargo run
```

### 自動化測試腳本
```bash
# 使用默認參數
./run_test.sh

# 使用自定義參數
./run_test.sh [epochs] [learning_rate] [batch_size] [optimizer] [hidden1] [hidden2] [val_freq]

# 例如：使用 Adam 優化器，更大的網絡
./run_test.sh 30 0.001 64 adam 256 128 5

# 完整功能腳本（包含 MNIST 數據集下載）
./test.sh 20 0.01 32 sgd 128 64 2
```

### 命令行參數
直接使用程序時可以指定以下參數：
```bash
cargo run --release -- --help

# 常用參數示例
cargo run --release -- --epochs 100 --learning-rate 0.001 --batch-size 64 --optimizer adam --hidden1 256 --hidden2 128 --verbose
```

**可調整參數：**
- `--epochs, -e`: 訓練輪數（默認：50）
- `--learning-rate, -l`: 學習率（默認：0.01）
- `--batch-size, -b`: 批次大小（默認：32）
- `--optimizer, -o`: 優化器類型，sgd 或 adam（默認：sgd）
- `--hidden1`: 第一隱藏層大小（默認：128）
- `--hidden2`: 第二隱藏層大小（默認：64）
- `--val-freq`: 驗證頻率，每 N 輪驗證一次（默認：2）
- `--verbose, -v`: 詳細輸出模式
- `--test-batch-size`: 測試批次大小（默認：100）

自動化測試腳本功能：
- 自動編譯程序
- 執行訓練和測試
- 解析測試結果
- 與歷史結果比較
- 保存訓練記錄（包含參數信息）

程式會自動創建模擬的手寫數字數據進行訓練，展示神經網路的學習過程。

## 訓練原理

詳細的神經網路訓練原理說明請參閱 [TEST.md](TEST.md)，包含：

- 前向傳播和反向傳播的數學原理
- 損失函數和優化算法詳解
- 代碼實現分析
- 訓練原理驗證實驗

```bash
# 運行快速訓練原理驗證（推薦）
./quick_test_principles.sh

# 運行完整訓練原理驗證實驗
./test_principles.sh
```

## 參數調優

查看 [TUNING.md](TUNING.md) 獲取詳細的參數調優指南。

```bash
# 運行參數調優示例
./examples.sh
```

## 架構

### 核心模組
- `tensor.rs` - 張量數據結構和基礎運算
- `nn.rs` - 神經網路層的實作
- `loss.rs` - 損失函數
- `optim.rs` - 優化器
- `autograd.rs` - 自動微分系統
- `model.rs` - 數字分類模型
- `dataset.rs` - 數據集載入和處理

### 腳本和工具
- `test.sh` - 完整測試腳本（含 MNIST 下載）
- `run_test.sh` - 簡化測試腳本
- `examples.sh` - 參數調優示例
- `test.bat` / `test_simple.bat` - Windows 批處理版本

### 文檔
- `README.md` - 項目說明和使用指南  
- `TUNING.md` - 參數調優指南
- `TEST.md` - 神經網路訓練原理詳細說明

### 實驗和測試
- `test_principles.sh` - 訓練原理驗證實驗腳本
