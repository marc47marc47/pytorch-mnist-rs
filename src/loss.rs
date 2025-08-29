use crate::tensor::Tensor;

#[allow(dead_code)]
pub trait Loss {
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor;
}

#[allow(dead_code)]
pub struct CrossEntropyLoss;

impl CrossEntropyLoss {
    #[allow(dead_code)]
    pub fn new() -> Self {
        CrossEntropyLoss
    }
}

impl Loss for CrossEntropyLoss {
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        assert_eq!(predictions.shape.len(), 2);
        assert_eq!(targets.shape.len(), 1);
        assert_eq!(predictions.shape[0], targets.shape[0]);
        
        let batch_size = predictions.shape[0];
        let num_classes = predictions.shape[1];
        let mut total_loss = 0.0;
        
        for i in 0..batch_size {
            let target_class = targets.data[i] as usize;
            assert!(target_class < num_classes);
            
            let prediction = predictions.get(&[i, target_class]);
            let loss = -prediction.ln();
            total_loss += loss;
        }
        
        Tensor::new(vec![total_loss / batch_size as f32], vec![1])
    }
}

#[allow(dead_code)]
pub struct MSELoss;

impl MSELoss {
    #[allow(dead_code)]
    pub fn new() -> Self {
        MSELoss
    }
}

impl Loss for MSELoss {
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        assert_eq!(predictions.shape, targets.shape);
        
        let mut total_loss = 0.0;
        for i in 0..predictions.data.len() {
            let diff = predictions.data[i] - targets.data[i];
            total_loss += diff * diff;
        }
        
        let mean_loss = total_loss / predictions.data.len() as f32;
        Tensor::new(vec![mean_loss], vec![1])
    }
}

pub fn softmax_cross_entropy_with_logits(logits: &Tensor, targets: &Tensor) -> Tensor {
    assert_eq!(logits.shape.len(), 2);
    assert_eq!(targets.shape.len(), 1);
    assert_eq!(logits.shape[0], targets.shape[0]);
    
    let batch_size = logits.shape[0];
    let num_classes = logits.shape[1];
    let mut total_loss = 0.0;
    
    for i in 0..batch_size {
        let target_class = targets.data[i] as usize;
        assert!(target_class < num_classes);
        
        let row_start = i * num_classes;
        let row_end = row_start + num_classes;
        let row_slice = &logits.data[row_start..row_end];
        
        let max_val = row_slice.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        
        let mut exp_sum = 0.0;
        for j in 0..num_classes {
            exp_sum += (row_slice[j] - max_val).exp();
        }
        
        let log_softmax = row_slice[target_class] - max_val - exp_sum.ln();
        total_loss -= log_softmax;
    }
    
    Tensor::new(vec![total_loss / batch_size as f32], vec![1])
}

pub fn accuracy(predictions: &Tensor, targets: &Tensor) -> f32 {
    assert_eq!(predictions.shape.len(), 2);
    assert_eq!(targets.shape.len(), 1);
    assert_eq!(predictions.shape[0], targets.shape[0]);
    
    let batch_size = predictions.shape[0];
    let num_classes = predictions.shape[1];
    let mut correct = 0;
    
    for i in 0..batch_size {
        let target_class = targets.data[i] as usize;
        
        let row_start = i * num_classes;
        let row_end = row_start + num_classes;
        let row_slice = &predictions.data[row_start..row_end];
        
        let predicted_class = row_slice.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(index, _)| index)
            .unwrap();
        
        if predicted_class == target_class {
            correct += 1;
        }
    }
    
    correct as f32 / batch_size as f32
}