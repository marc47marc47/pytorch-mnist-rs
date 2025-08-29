use crate::tensor::Tensor;
use serde::{Deserialize, Serialize};

pub trait Module {
    fn forward(&mut self, input: &Tensor) -> Tensor;
    #[allow(dead_code)]
    fn parameters(&self) -> Vec<&Tensor>;
    fn parameters_mut(&mut self) -> Vec<&mut Tensor>;
    fn zero_grad(&mut self);
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize, bias: bool) -> Self {
        let mut weight = Tensor::xavier_uniform(vec![out_features, in_features]);
        weight.requires_grad(true);
        
        let bias = if bias {
            let mut b = Tensor::zeros(vec![out_features]);
            b.requires_grad(true);
            Some(b)
        } else {
            None
        };

        Self { weight, bias }
    }
}

impl Module for Linear {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        let output = input.matmul(&self.weight.t());
        
        if let Some(ref bias) = self.bias {
            let mut result_data = output.data.clone();
            let batch_size = output.shape[0];
            let out_features = output.shape[1];
            
            for i in 0..batch_size {
                for j in 0..out_features {
                    result_data[i * out_features + j] += bias.data[j];
                }
            }
            
            Tensor::new(result_data, output.shape)
        } else {
            output
        }
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut params = vec![&self.weight];
        if let Some(ref bias) = self.bias {
            params.push(bias);
        }
        params
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = vec![&mut self.weight];
        if let Some(ref mut bias) = self.bias {
            params.push(bias);
        }
        params
    }

    fn zero_grad(&mut self) {
        self.weight.zero_grad();
        if let Some(ref mut bias) = self.bias {
            bias.zero_grad();
        }
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct ReLU;

impl ReLU {
    pub fn new() -> Self {
        ReLU
    }
}

impl Module for ReLU {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        let result_data: Vec<f32> = input.data.iter().map(|&x| x.max(0.0)).collect();
        Tensor::new(result_data, input.shape.clone())
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![]
    }

    fn zero_grad(&mut self) {}
}

#[allow(dead_code)]
pub struct Sigmoid;

impl Sigmoid {
    #[allow(dead_code)]
    pub fn new() -> Self {
        Sigmoid
    }
}

impl Module for Sigmoid {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        let result_data: Vec<f32> = input.data.iter()
            .map(|&x| 1.0 / (1.0 + (-x).exp()))
            .collect();
        Tensor::new(result_data, input.shape.clone())
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![]
    }

    fn zero_grad(&mut self) {}
}

#[allow(dead_code)]
pub struct Softmax {
    pub dim: usize,
}

impl Softmax {
    #[allow(dead_code)]
    pub fn new(dim: usize) -> Self {
        Softmax { dim }
    }
}

impl Module for Softmax {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        assert_eq!(self.dim, 1);
        assert_eq!(input.shape.len(), 2);
        
        let batch_size = input.shape[0];
        let num_classes = input.shape[1];
        let mut result_data = vec![0.0; batch_size * num_classes];
        
        for i in 0..batch_size {
            let row_start = i * num_classes;
            let row_end = row_start + num_classes;
            let row_slice = &input.data[row_start..row_end];
            
            let max_val = row_slice.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            
            let mut exp_sum = 0.0;
            for j in 0..num_classes {
                let exp_val = (row_slice[j] - max_val).exp();
                result_data[row_start + j] = exp_val;
                exp_sum += exp_val;
            }
            
            for j in 0..num_classes {
                result_data[row_start + j] /= exp_sum;
            }
        }
        
        Tensor::new(result_data, input.shape.clone())
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![]
    }

    fn zero_grad(&mut self) {}
}

#[allow(dead_code)]
pub struct Sequential {
    pub layers: Vec<Box<dyn Module>>,
}

impl Sequential {
    #[allow(dead_code)]
    pub fn new() -> Self {
        Sequential {
            layers: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub fn add<M: Module + 'static>(mut self, layer: M) -> Self {
        self.layers.push(Box::new(layer));
        self
    }
}

impl Module for Sequential {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        let mut output = input.clone();
        for layer in &mut self.layers {
            output = layer.forward(&output);
        }
        output
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut params = Vec::new();
        for layer in &self.layers {
            params.extend(layer.parameters());
        }
        params
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = Vec::new();
        for layer in &mut self.layers {
            params.extend(layer.parameters_mut());
        }
        params
    }

    fn zero_grad(&mut self) {
        for layer in &mut self.layers {
            layer.zero_grad();
        }
    }
}