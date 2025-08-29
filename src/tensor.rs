use std::ops::{Add, Mul, Sub};
use rand::{thread_rng, Rng};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
    pub requires_grad: bool,
    pub grad: Option<Box<Tensor>>,
}

impl Tensor {
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Self {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        Self {
            data,
            shape,
            requires_grad: false,
            grad: None,
        }
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let size = shape.iter().product::<usize>();
        Self::new(vec![0.0; size], shape)
    }

    #[allow(dead_code)]
    pub fn ones(shape: Vec<usize>) -> Self {
        let size = shape.iter().product::<usize>();
        Self::new(vec![1.0; size], shape)
    }

    #[allow(dead_code)]
    pub fn randn(shape: Vec<usize>) -> Self {
        let size = shape.iter().product::<usize>();
        let mut rng = thread_rng();
        let data: Vec<f32> = (0..size).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect();
        Self::new(data, shape)
    }

    pub fn xavier_uniform(shape: Vec<usize>) -> Self {
        let mut rng = thread_rng();
        let fan_in = if shape.len() > 1 { shape[1] } else { 1 };
        let fan_out = if shape.len() > 0 { shape[0] } else { 1 };
        let limit = (6.0 / (fan_in + fan_out) as f32).sqrt();
        
        let size = shape.iter().product::<usize>();
        let data: Vec<f32> = (0..size)
            .map(|_| rng.gen::<f32>() * 2.0 * limit - limit)
            .collect();
        Self::new(data, shape)
    }

    pub fn requires_grad(&mut self, requires_grad: bool) {
        self.requires_grad = requires_grad;
        if requires_grad && self.grad.is_none() {
            self.grad = Some(Box::new(Tensor::zeros(self.shape.clone())));
        }
    }

    #[allow(dead_code)]
    pub fn backward(&mut self) {
        if !self.requires_grad {
            return;
        }
        
        if self.grad.is_none() {
            self.grad = Some(Box::new(Tensor::ones(self.shape.clone())));
        }
    }

    pub fn zero_grad(&mut self) {
        if let Some(ref mut grad) = self.grad {
            grad.data.fill(0.0);
        }
    }

    pub fn get(&self, indices: &[usize]) -> f32 {
        let idx = self.compute_index(indices);
        self.data[idx]
    }

    pub fn set(&mut self, indices: &[usize], value: f32) {
        let idx = self.compute_index(indices);
        self.data[idx] = value;
    }

    fn compute_index(&self, indices: &[usize]) -> usize {
        assert_eq!(indices.len(), self.shape.len());
        let mut idx = 0;
        let mut stride = 1;
        
        for i in (0..self.shape.len()).rev() {
            idx += indices[i] * stride;
            stride *= self.shape[i];
        }
        idx
    }

    #[allow(dead_code)]
    pub fn reshape(&self, new_shape: Vec<usize>) -> Self {
        assert_eq!(
            self.data.len(),
            new_shape.iter().product::<usize>(),
            "Cannot reshape tensor: size mismatch"
        );
        
        Self {
            data: self.data.clone(),
            shape: new_shape.clone(),
            requires_grad: self.requires_grad,
            grad: if self.requires_grad {
                Some(Box::new(Tensor::zeros(new_shape)))
            } else {
                None
            },
        }
    }

    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape.len(), 2);
        assert_eq!(other.shape.len(), 2);
        assert_eq!(self.shape[1], other.shape[0]);

        let rows = self.shape[0];
        let cols = other.shape[1];
        let inner = self.shape[1];
        
        let mut result_data = vec![0.0; rows * cols];
        
        for i in 0..rows {
            for j in 0..cols {
                let mut sum = 0.0;
                for k in 0..inner {
                    sum += self.get(&[i, k]) * other.get(&[k, j]);
                }
                result_data[i * cols + j] = sum;
            }
        }
        
        Tensor::new(result_data, vec![rows, cols])
    }

    pub fn t(&self) -> Tensor {
        assert_eq!(self.shape.len(), 2);
        let rows = self.shape[0];
        let cols = self.shape[1];
        
        let mut result_data = vec![0.0; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                result_data[j * rows + i] = self.get(&[i, j]);
            }
        }
        
        Tensor::new(result_data, vec![cols, rows])
    }

    #[allow(dead_code)]
    pub fn sum(&self, dim: Option<usize>) -> Tensor {
        match dim {
            None => {
                let sum: f32 = self.data.iter().sum();
                Tensor::new(vec![sum], vec![1])
            }
            Some(d) => {
                assert!(d < self.shape.len());
                let mut new_shape = self.shape.clone();
                new_shape.remove(d);
                if new_shape.is_empty() {
                    new_shape.push(1);
                }
                
                let new_size = new_shape.iter().product::<usize>();
                let mut result_data = vec![0.0; new_size];
                
                let stride = self.shape[d..].iter().product::<usize>() / self.shape[d];
                let outer_size = self.shape[..d].iter().product::<usize>();
                
                for outer in 0..outer_size {
                    for inner in 0..stride {
                        let mut sum = 0.0;
                        for i in 0..self.shape[d] {
                            let idx = outer * self.shape[d] * stride + i * stride + inner;
                            sum += self.data[idx];
                        }
                        result_data[outer * stride + inner] = sum;
                    }
                }
                
                Tensor::new(result_data, new_shape)
            }
        }
    }

    #[allow(dead_code)]
    pub fn mean(&self, dim: Option<usize>) -> Tensor {
        match dim {
            None => {
                let mean = self.data.iter().sum::<f32>() / self.data.len() as f32;
                Tensor::new(vec![mean], vec![1])
            }
            Some(d) => {
                let sum_tensor = self.sum(Some(d));
                let divisor = self.shape[d] as f32;
                sum_tensor * divisor.recip()
            }
        }
    }
}

impl Add for Tensor {
    type Output = Tensor;
    
    fn add(self, other: Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape);
        let result_data: Vec<f32> = self.data.iter()
            .zip(other.data.iter())
            .map(|(a, b)| a + b)
            .collect();
        Tensor::new(result_data, self.shape)
    }
}

impl Add<f32> for Tensor {
    type Output = Tensor;
    
    fn add(self, scalar: f32) -> Tensor {
        let result_data: Vec<f32> = self.data.iter().map(|x| x + scalar).collect();
        Tensor::new(result_data, self.shape)
    }
}

impl Sub for Tensor {
    type Output = Tensor;
    
    fn sub(self, other: Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape);
        let result_data: Vec<f32> = self.data.iter()
            .zip(other.data.iter())
            .map(|(a, b)| a - b)
            .collect();
        Tensor::new(result_data, self.shape)
    }
}

impl Mul for Tensor {
    type Output = Tensor;
    
    fn mul(self, other: Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape);
        let result_data: Vec<f32> = self.data.iter()
            .zip(other.data.iter())
            .map(|(a, b)| a * b)
            .collect();
        Tensor::new(result_data, self.shape)
    }
}

impl Mul<f32> for Tensor {
    type Output = Tensor;
    
    fn mul(self, scalar: f32) -> Tensor {
        let result_data: Vec<f32> = self.data.iter().map(|x| x * scalar).collect();
        Tensor::new(result_data, self.shape)
    }
}