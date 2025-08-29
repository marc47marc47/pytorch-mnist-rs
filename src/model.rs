use crate::tensor::Tensor;
use crate::nn::{Module, Linear, ReLU};
use crate::autograd::{compute_gradients_linear, compute_gradients_relu, compute_gradients_softmax_cross_entropy};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter};

#[derive(Serialize, Deserialize, Clone)]
pub struct DigitClassifier {
    pub fc1: Linear,
    pub relu1: ReLU,
    pub fc2: Linear,
    pub relu2: ReLU,
    pub fc3: Linear,
}

impl DigitClassifier {
    #[allow(dead_code)]
    pub fn new() -> Self {
        Self::new_with_sizes(128, 64)
    }
    
    pub fn new_with_sizes(hidden1: usize, hidden2: usize) -> Self {
        Self {
            fc1: Linear::new(784, hidden1, true), // 28x28 = 784 input features
            relu1: ReLU::new(),
            fc2: Linear::new(hidden1, hidden2, true),
            relu2: ReLU::new(),
            fc3: Linear::new(hidden2, 10, true), // 10 output classes (0-9)
        }
    }

    pub fn forward(&mut self, input: &Tensor) -> Tensor {
        let x = self.fc1.forward(input);
        let x = self.relu1.forward(&x);
        let x = self.fc2.forward(&x);
        let x = self.relu2.forward(&x);
        self.fc3.forward(&x)
    }

    pub fn backward(&mut self, input: &Tensor, targets: &Tensor) -> Tensor {
        let x1 = self.fc1.forward(input);
        let x2 = self.relu1.forward(&x1);
        let x3 = self.fc2.forward(&x2);
        let x4 = self.relu2.forward(&x3);
        let logits = self.fc3.forward(&x4);

        let grad_logits = compute_gradients_softmax_cross_entropy(&logits, targets);
        
        let grad_x4 = compute_gradients_linear(&x4, &mut self.fc3.weight, &mut self.fc3.bias, &grad_logits);
        
        let grad_x3 = compute_gradients_relu(&x3, &grad_x4);
        
        let grad_x2 = compute_gradients_linear(&x2, &mut self.fc2.weight, &mut self.fc2.bias, &grad_x3);
        
        let grad_x1 = compute_gradients_relu(&x1, &grad_x2);
        
        let _grad_input = compute_gradients_linear(input, &mut self.fc1.weight, &mut self.fc1.bias, &grad_x1);

        logits
    }

    pub fn parameters(&mut self) -> Vec<&mut Tensor> {
        let mut params = Vec::new();
        params.extend(self.fc1.parameters_mut());
        params.extend(self.fc2.parameters_mut());
        params.extend(self.fc3.parameters_mut());
        params
    }

    pub fn zero_grad(&mut self) {
        self.fc1.zero_grad();
        self.fc2.zero_grad();
        self.fc3.zero_grad();
    }

    /// 保存模型到文件
    pub fn save(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        serde_json::to_writer(writer, self)?;
        println!("模型已保存到: {}", path);
        Ok(())
    }

    /// 從文件載入模型
    #[allow(dead_code)]
    pub fn load(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let model = serde_json::from_reader(reader)?;
        println!("模型已從 {} 載入", path);
        Ok(model)
    }

    /// 保存模型檢查點（包含訓練信息）
    pub fn save_checkpoint(&self, path: &str, epoch: usize, loss: f32, accuracy: f32) -> Result<(), Box<dyn std::error::Error>> {
        let checkpoint = ModelCheckpoint {
            model: self.clone(),
            epoch,
            loss,
            accuracy,
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_secs(),
        };
        
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        serde_json::to_writer(writer, &checkpoint)?;
        println!("檢查點已保存到: {} (Epoch: {}, Loss: {:.4}, Accuracy: {:.2}%)", 
                 path, epoch, loss, accuracy * 100.0);
        Ok(())
    }

    /// 從檢查點載入模型
    pub fn load_checkpoint(path: &str) -> Result<(Self, ModelCheckpointInfo), Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let checkpoint: ModelCheckpoint = serde_json::from_reader(reader)?;
        
        let info = ModelCheckpointInfo {
            epoch: checkpoint.epoch,
            loss: checkpoint.loss,
            accuracy: checkpoint.accuracy,
            timestamp: checkpoint.timestamp,
        };
        
        println!("檢查點已從 {} 載入 (Epoch: {}, Loss: {:.4}, Accuracy: {:.2}%)", 
                 path, info.epoch, info.loss, info.accuracy * 100.0);
        
        Ok((checkpoint.model, info))
    }
}

#[derive(Serialize, Deserialize)]
struct ModelCheckpoint {
    model: DigitClassifier,
    epoch: usize,
    loss: f32,
    accuracy: f32,
    timestamp: u64,
}

#[derive(Debug)]
pub struct ModelCheckpointInfo {
    pub epoch: usize,
    pub loss: f32,
    pub accuracy: f32,
    #[allow(dead_code)]
    pub timestamp: u64,
}