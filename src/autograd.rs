use crate::tensor::Tensor;

pub fn compute_gradients_linear(
    input: &Tensor,
    weight: &mut Tensor,
    bias: &mut Option<Tensor>,
    grad_output: &Tensor,
) -> Tensor {
    let batch_size = input.shape[0];
    let in_features = input.shape[1];
    let out_features = weight.shape[0];
    
    assert_eq!(grad_output.shape, [batch_size, out_features]);
    
    let grad_input_data = vec![0.0; batch_size * in_features];
    let mut grad_input = Tensor::new(grad_input_data, vec![batch_size, in_features]);
    
    for i in 0..batch_size {
        for j in 0..in_features {
            let mut sum = 0.0;
            for k in 0..out_features {
                sum += grad_output.get(&[i, k]) * weight.get(&[k, j]);
            }
            grad_input.set(&[i, j], sum);
        }
    }
    
    if let Some(ref mut weight_grad) = weight.grad {
        for i in 0..out_features {
            for j in 0..in_features {
                let mut sum = 0.0;
                for b in 0..batch_size {
                    sum += grad_output.get(&[b, i]) * input.get(&[b, j]);
                }
                let current_grad = weight_grad.get(&[i, j]);
                weight_grad.set(&[i, j], current_grad + sum);
            }
        }
    }
    
    if let Some(bias_tensor) = bias {
        if let Some(ref mut bias_grad) = bias_tensor.grad {
            for i in 0..out_features {
                let mut sum = 0.0;
                for b in 0..batch_size {
                    sum += grad_output.get(&[b, i]);
                }
                let current_grad = bias_grad.data[i];
                bias_grad.data[i] = current_grad + sum;
            }
        }
    }
    
    grad_input
}

pub fn compute_gradients_relu(input: &Tensor, grad_output: &Tensor) -> Tensor {
    assert_eq!(input.shape, grad_output.shape);
    
    let grad_input_data: Vec<f32> = input.data.iter()
        .zip(grad_output.data.iter())
        .map(|(&x, &grad)| if x > 0.0 { grad } else { 0.0 })
        .collect();
    
    Tensor::new(grad_input_data, input.shape.clone())
}

pub fn compute_gradients_softmax_cross_entropy(
    logits: &Tensor,
    targets: &Tensor,
) -> Tensor {
    assert_eq!(logits.shape.len(), 2);
    assert_eq!(targets.shape.len(), 1);
    assert_eq!(logits.shape[0], targets.shape[0]);
    
    let batch_size = logits.shape[0];
    let num_classes = logits.shape[1];
    let mut grad_data = vec![0.0; batch_size * num_classes];
    
    for i in 0..batch_size {
        let target_class = targets.data[i] as usize;
        
        let row_start = i * num_classes;
        let row_end = row_start + num_classes;
        let row_slice = &logits.data[row_start..row_end];
        
        let max_val = row_slice.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        
        let mut exp_vals = vec![0.0; num_classes];
        let mut exp_sum = 0.0;
        for j in 0..num_classes {
            exp_vals[j] = (row_slice[j] - max_val).exp();
            exp_sum += exp_vals[j];
        }
        
        for j in 0..num_classes {
            let softmax_val = exp_vals[j] / exp_sum;
            grad_data[row_start + j] = softmax_val;
            if j == target_class {
                grad_data[row_start + j] -= 1.0;
            }
        }
        
        for j in 0..num_classes {
            grad_data[row_start + j] /= batch_size as f32;
        }
    }
    
    Tensor::new(grad_data, logits.shape.clone())
}