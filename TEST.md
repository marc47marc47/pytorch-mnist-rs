# PyTorch-RS 神經網路訓練原理說明

## 概述

本文檔詳細說明 PyTorch-RS 中神經網路的訓練原理，包括前向傳播、反向傳播、優化算法等核心概念。

## 目錄

1. [網路架構](#網路架構)
2. [前向傳播 (Forward Propagation)](#前向傳播)
3. [損失函數 (Loss Function)](#損失函數)
4. [反向傳播 (Backpropagation)](#反向傳播)
5. [優化器 (Optimizers)](#優化器)
6. [訓練流程](#訓練流程)
7. [代碼實現分析](#代碼實現分析)
8. [測試和驗證](#測試和驗證)

---

## 網路架構

PyTorch-RS 使用 3 層全連接神經網路進行手寫數字分類：

```
輸入層 (784) → 隱藏層1 (128) → ReLU → 隱藏層2 (64) → ReLU → 輸出層 (10)
```

### 層級詳細說明

1. **輸入層**: 784 個神經元 (28×28 像素的平坦化圖像)
2. **隱藏層 1**: 128 個神經元 + ReLU 激活函數
3. **隱藏層 2**: 64 個神經元 + ReLU 激活函數  
4. **輸出層**: 10 個神經元 (對應數字 0-9)

```rust
// 代碼實現 (src/model.rs)
pub struct DigitClassifier {
    pub fc1: Linear,    // 784 → 128
    pub relu1: ReLU,
    pub fc2: Linear,    // 128 → 64
    pub relu2: ReLU,
    pub fc3: Linear,    // 64 → 10
}
```

---

## 前向傳播

### 數學原理

前向傳播是數據從輸入層流向輸出層的過程：

1. **線性變換**: `z = W × x + b`
   - `W`: 權重矩陣
   - `x`: 輸入向量
   - `b`: 偏置向量
   - `z`: 線性輸出

2. **激活函數**: `a = f(z)`
   - ReLU: `f(z) = max(0, z)`
   - 引入非線性，使網路能學習複雜模式

### 完整前向傳播過程

```
輸入: x₀ (784維向量)

第一層:
z₁ = W₁ × x₀ + b₁  (128維)
a₁ = ReLU(z₁)      (128維)

第二層:
z₂ = W₂ × a₁ + b₂  (64維)
a₂ = ReLU(z₂)      (64維)

第三層:
z₃ = W₃ × a₂ + b₃  (10維)
輸出: logits = z₃   (10維原始分數)
```

### 代碼實現

```rust
// src/model.rs - forward 函數
pub fn forward(&mut self, input: &Tensor) -> Tensor {
    let x = self.fc1.forward(input);  // 線性變換 1
    let x = self.relu1.forward(&x);   // ReLU 激活 1
    let x = self.fc2.forward(&x);     // 線性變換 2
    let x = self.relu2.forward(&x);   // ReLU 激活 2
    self.fc3.forward(&x)              // 線性變換 3 (輸出 logits)
}
```

---

## 損失函數

### Softmax Cross-Entropy Loss

我們使用 Softmax Cross-Entropy 作為損失函數，這是多分類問題的標準選擇。

#### 數學公式

1. **Softmax 概率計算**:
   ```
   p_i = exp(z_i) / Σ(exp(z_j))
   ```
   - 將 logits 轉換為概率分布
   - 所有概率和為 1

2. **Cross-Entropy Loss**:
   ```
   L = -Σ y_i × log(p_i)
   ```
   - `y_i`: 真實標籤 (one-hot)
   - `p_i`: 預測概率

3. **簡化形式** (對於 one-hot 標籤):
   ```
   L = -log(p_target)
   ```
   - 只計算正確類別的負對數概率

#### 為什麼使用這個損失函數？

- **概率解釋**: Softmax 輸出可以解釋為各類別的概率
- **梯度特性**: 具有良好的梯度性質，便於訓練
- **穩定性**: 數值計算穩定

### 代碼實現

```rust
// src/loss.rs
pub fn softmax_cross_entropy_with_logits(logits: &Tensor, targets: &Tensor) -> Tensor {
    // 1. 數值穩定的 Softmax 計算
    let max_val = row_slice.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    
    // 2. 計算 exp 和歸一化
    let exp_sum = row_slice.iter()
        .map(|&x| (x - max_val).exp())
        .sum::<f32>();
    
    // 3. 計算 log-softmax 並求損失
    let log_softmax = logits[target] - max_val - exp_sum.ln();
    let loss = -log_softmax;
}
```

---

## 反向傳播

反向傳播是神經網路訓練的核心，通過鏈式法則計算梯度。

### 數學原理

#### 鏈式法則
```
∂L/∂W₁ = ∂L/∂z₃ × ∂z₃/∂a₂ × ∂a₂/∂z₂ × ∂z₂/∂a₁ × ∂a₁/∂z₁ × ∂z₁/∂W₁
```

#### 逐層梯度計算

1. **輸出層梯度** (Softmax + Cross-Entropy):
   ```
   ∂L/∂z₃ = p - y
   ```
   - `p`: Softmax 概率
   - `y`: 真實標籤 (one-hot)

2. **線性層梯度**:
   ```
   ∂L/∂W = ∂L/∂z × x^T
   ∂L/∂b = ∂L/∂z
   ∂L/∂x = W^T × ∂L/∂z
   ```

3. **ReLU 梯度**:
   ```
   ∂L/∂z = ∂L/∂a × ∂a/∂z
   其中 ∂a/∂z = 1 if z > 0, else 0
   ```

### 完整反向傳播流程

```
前向: x₀ → z₁ → a₁ → z₂ → a₂ → z₃ → loss
反向: ←∂L/∂x₀ ←∂L/∂z₁ ←∂L/∂a₁ ←∂L/∂z₂ ←∂L/∂a₂ ←∂L/∂z₃

步驟:
1. ∂L/∂z₃ = softmax_grad(z₃, target)
2. ∂L/∂a₂ = compute_gradients_linear(a₂, W₃, b₃, ∂L/∂z₃)
3. ∂L/∂z₂ = compute_gradients_relu(z₂, ∂L/∂a₂)
4. ∂L/∂a₁ = compute_gradients_linear(a₁, W₂, b₂, ∂L/∂z₂)
5. ∂L/∂z₁ = compute_gradients_relu(z₁, ∂L/∂a₁)
6. ∂L/∂x₀ = compute_gradients_linear(x₀, W₁, b₁, ∂L/∂z₁)
```

### 代碼實現

```rust
// src/model.rs - backward 函數
pub fn backward(&mut self, input: &Tensor, targets: &Tensor) -> Tensor {
    // 前向傳播 (保存中間結果)
    let x1 = self.fc1.forward(input);
    let x2 = self.relu1.forward(&x1);
    let x3 = self.fc2.forward(&x2);
    let x4 = self.relu2.forward(&x3);
    let logits = self.fc3.forward(&x4);

    // 反向傳播
    let grad_logits = compute_gradients_softmax_cross_entropy(&logits, targets);
    let grad_x4 = compute_gradients_linear(&x4, &mut self.fc3.weight, &mut self.fc3.bias, &grad_logits);
    let grad_x3 = compute_gradients_relu(&x3, &grad_x4);
    let grad_x2 = compute_gradients_linear(&x2, &mut self.fc2.weight, &mut self.fc2.bias, &grad_x3);
    let grad_x1 = compute_gradients_relu(&x1, &grad_x2);
    let _grad_input = compute_gradients_linear(input, &mut self.fc1.weight, &mut self.fc1.bias, &grad_x1);

    logits
}
```

---

## 優化器

優化器負責使用梯度更新網路參數。

### SGD (Stochastic Gradient Descent)

#### 基本 SGD
```
W = W - η × ∇W
```
- `η`: 學習率
- `∇W`: 權重梯度

#### 帶動量的 SGD
```
v = β × v + ∇W
W = W - η × v
```
- `β`: 動量係數 (通常 0.9)
- `v`: 動量向量

#### 特點
- **優點**: 簡單穩定，理論基礎牢固
- **缺點**: 收斂速度較慢，需要手動調整學習率

### Adam (Adaptive Moment Estimation)

#### 算法步驟
```
1. 計算梯度: g = ∇W
2. 更新一階矩估計: m = β₁ × m + (1-β₁) × g
3. 更新二階矩估計: v = β₂ × v + (1-β₂) × g²
4. 偏差修正: m̂ = m / (1-β₁^t), v̂ = v / (1-β₂^t)
5. 參數更新: W = W - η × m̂ / (√v̂ + ε)
```

#### 參數設定
- `β₁ = 0.9`: 一階矩衰減率
- `β₂ = 0.999`: 二階矩衰減率  
- `ε = 1e-8`: 防止除零的小常數

#### 特點
- **優點**: 自適應學習率，收斂快，對超參數不敏感
- **缺點**: 內存使用較多，有時會出現泛化性能問題

### 代碼實現

```rust
// SGD 實現 (src/optim.rs)
impl Optimizer for SGD {
    fn step(&mut self, mut parameters: Vec<&mut Tensor>) {
        for param in parameters.iter_mut() {
            if let Some(ref grad) = param.grad {
                for j in 0..param.data.len() {
                    param.data[j] -= self.lr * grad.data[j];
                }
            }
        }
    }
}

// Adam 實現
impl Optimizer for Adam {
    fn step(&mut self, mut parameters: Vec<&mut Tensor>) {
        self.step_count += 1;
        
        for (i, param) in parameters.iter_mut().enumerate() {
            if let Some(ref grad) = param.grad {
                // 初始化動量緩衝區
                if self.exp_avg[i].is_none() {
                    self.exp_avg[i] = Some(Tensor::zeros(param.shape.clone()));
                    self.exp_avg_sq[i] = Some(Tensor::zeros(param.shape.clone()));
                }
                
                let exp_avg = self.exp_avg[i].as_mut().unwrap();
                let exp_avg_sq = self.exp_avg_sq[i].as_mut().unwrap();

                for j in 0..param.data.len() {
                    // 更新一階和二階矩估計
                    exp_avg.data[j] = self.beta1 * exp_avg.data[j] + (1.0 - self.beta1) * grad.data[j];
                    exp_avg_sq.data[j] = self.beta2 * exp_avg_sq.data[j] 
                        + (1.0 - self.beta2) * grad.data[j] * grad.data[j];

                    // 偏差修正
                    let bias_correction1 = 1.0 - self.beta1.powi(self.step_count as i32);
                    let bias_correction2 = 1.0 - self.beta2.powi(self.step_count as i32);

                    let corrected_exp_avg = exp_avg.data[j] / bias_correction1;
                    let corrected_exp_avg_sq = exp_avg_sq.data[j] / bias_correction2;

                    // 參數更新
                    param.data[j] -= self.lr * corrected_exp_avg 
                        / (corrected_exp_avg_sq.sqrt() + self.eps);
                }
            }
        }
    }
}
```

---

## 訓練流程

### 完整訓練循環

```rust
// src/main.rs 主訓練循環
for epoch in 0..num_epochs {
    train_loader.reset();
    let mut epoch_loss = 0.0;
    let mut epoch_accuracy = 0.0;
    let mut num_batches = 0;
    
    // 批次訓練
    while let Some((batch_images, batch_labels)) = train_loader.next_batch() {
        // 1. 清零梯度
        model.zero_grad();
        
        // 2. 前向傳播 + 反向傳播
        let logits = model.backward(&batch_images, &batch_labels);
        
        // 3. 計算損失和準確度
        let loss = softmax_cross_entropy_with_logits(&logits, &batch_labels);
        let acc = accuracy(&logits, &batch_labels);
        
        // 4. 參數更新
        let parameters = model.parameters();
        optimizer.step(parameters);
        
        // 5. 統計
        epoch_loss += loss.data[0];
        epoch_accuracy += acc;
        num_batches += 1;
    }
    
    // 6. 驗證 (可選)
    if (epoch + 1) % args.val_freq == 0 {
        let (val_loss, val_accuracy) = evaluate(&mut model, &mut test_loader);
        println!("Validation: Loss = {:.4}, Accuracy = {:.2}%", 
                 val_loss, val_accuracy * 100.0);
    }
}
```

### 訓練步驟詳解

1. **數據載入**: 
   - 小批次處理 (Mini-batch)
   - 數據打亂 (Shuffling)

2. **前向傳播**: 
   - 計算預測結果
   - 計算損失函數

3. **反向傳播**: 
   - 計算梯度
   - 梯度累積

4. **參數更新**: 
   - 使用優化器更新權重
   - 清零梯度緩衝區

5. **評估**: 
   - 計算訓練準確度
   - 定期驗證

---

## 代碼實現分析

### 關鍵設計決策

1. **張量抽象** (`src/tensor.rs`):
   ```rust
   pub struct Tensor {
       pub data: Vec<f32>,      // 數據存儲
       pub shape: Vec<usize>,   // 形狀信息
       pub requires_grad: bool, // 是否需要梯度
       pub grad: Option<Box<Tensor>>, // 梯度存儲
   }
   ```

2. **模塊化設計** (`src/nn.rs`):
   ```rust
   pub trait Module {
       fn forward(&mut self, input: &Tensor) -> Tensor;
       fn parameters_mut(&mut self) -> Vec<&mut Tensor>;
       fn zero_grad(&mut self);
   }
   ```

3. **優化器抽象** (`src/optim.rs`):
   ```rust
   pub trait Optimizer {
       fn step(&mut self, parameters: Vec<&mut Tensor>);
   }
   ```

### 數值穩定性考慮

1. **Softmax 穩定性**:
   ```rust
   // 減去最大值防止 exp 溢出
   let max_val = row_slice.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
   let exp_val = (x - max_val).exp();
   ```

2. **梯度裁剪** (可擴展):
   ```rust
   // 防止梯度爆炸
   if grad_norm > max_norm {
       grad *= max_norm / grad_norm;
   }
   ```

---

## 測試和驗證

### 訓練原理驗證腳本

提供了兩種驗證腳本來測試訓練原理：

1. **快速驗證** (推薦開始使用):
   ```bash
   # 運行快速原理驗證實驗（約 2-3 分鐘）
   ./quick_test_principles.sh
   ```

2. **完整驗證**:
   ```bash
   # 運行完整的訓練原理驗證實驗（約 10-15 分鐘）
   ./test_principles.sh
   ```

這些腳本會自動測試：
- 不同學習率的影響
- SGD vs Adam 優化器比較  
- 網絡容量對性能的影響
- 批次大小的作用（僅完整版）

### 單元測試策略

1. **前向傳播測試**:
   ```bash
   # 測試單層前向傳播
   cargo run --release -- --epochs 1 --verbose
   ```

2. **梯度檢查**:
   ```rust
   // 數值梯度 vs 解析梯度
   let numerical_grad = (f(x + h) - f(x - h)) / (2.0 * h);
   let analytical_grad = compute_gradient(x);
   assert!((numerical_grad - analytical_grad).abs() < 1e-5);
   ```

3. **優化器測試**:
   ```bash
   # 比較 SGD vs Adam
   ./run_test.sh 10 0.01 32 sgd 128 64 2
   ./run_test.sh 10 0.001 32 adam 128 64 2
   ```

### 性能指標

1. **損失下降**: 訓練過程中損失應該持續下降
2. **準確度提升**: 分類準確度應該逐步改善
3. **收斂速度**: 不同優化器的收斂速度比較
4. **泛化能力**: 訓練集 vs 驗證集性能差距

### 調試技巧

1. **梯度檢查**:
   ```rust
   // 檢查梯度是否為 NaN 或無限大
   if grad.iter().any(|&x| !x.is_finite()) {
       panic!("發現無效梯度!");
   }
   ```

2. **激活值監控**:
   ```rust
   // 監控激活值分布
   let mean_activation = activations.iter().sum::<f32>() / activations.len() as f32;
   println!("平均激活值: {:.4}", mean_activation);
   ```

3. **學習率調整**:
   ```bash
   # 如果損失不下降，嘗試降低學習率
   ./run_test.sh 20 0.001 32 sgd 128 64 2
   ```

---

## 實驗結果分析

### 典型訓練曲線

```
Epoch 1/50: Loss = 2.1816, Accuracy = 22.17%
Epoch 2/50: Loss = 2.0091, Accuracy = 30.86%
Epoch 3/50: Loss = 1.8812, Accuracy = 31.25%
...
Final: Loss = 1.7363, Accuracy = 28.80%
```

### 參數影響分析

1. **學習率影響**:
   - 過高 (0.1+): 訓練不穩定，損失震蕩
   - 適中 (0.01-0.05): 穩定收斂
   - 過低 (0.001-): 收斂緩慢

2. **網絡容量影響**:
   - 小網絡 (64,32): 欠擬合，準確度上限低
   - 中網絡 (128,64): 平衡點，適合 MNIST
   - 大網絡 (512,256): 可能過擬合，訓練時間長

3. **優化器比較**:
   - SGD: 穩定但收斂慢
   - Adam: 快速收斂，對學習率不敏感

---

## 結論

PyTorch-RS 實現了一個完整的神經網路訓練框架，包括：

- ✅ 完整的前向和反向傳播
- ✅ 多種優化算法 (SGD, Adam)
- ✅ 模塊化設計，易於擴展
- ✅ 數值穩定的實現
- ✅ 參數化訓練腳本

通過本文檔的說明，您應該能夠：
1. 理解神經網路的基本訓練原理
2. 掌握前向傳播和反向傳播的數學原理
3. 了解不同優化算法的特點
4. 能夠調試和優化訓練過程
5. 進行實驗和結果分析

### 進一步學習

- 嘗試實現其他激活函數 (Sigmoid, Tanh)
- 添加正則化技術 (Dropout, Weight Decay)
- 實現更複雜的網路架構 (CNN, RNN)
- 優化數值計算性能 (並行化, SIMD)

---

*本文檔基於 PyTorch-RS 代碼實現，持續更新中...*