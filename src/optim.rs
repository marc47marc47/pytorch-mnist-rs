use crate::tensor::Tensor;

pub trait Optimizer {
    fn step(&mut self, parameters: Vec<&mut Tensor>);
    #[allow(dead_code)]
    fn zero_grad(&self, parameters: Vec<&mut Tensor>) {
        for param in parameters {
            param.zero_grad();
        }
    }
}

pub struct SGD {
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    momentum_buffers: Vec<Option<Tensor>>,
}

impl SGD {
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            momentum: 0.0,
            weight_decay: 0.0,
            momentum_buffers: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub fn new_with_momentum(lr: f32, momentum: f32) -> Self {
        Self {
            lr,
            momentum,
            weight_decay: 0.0,
            momentum_buffers: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub fn new_with_weight_decay(lr: f32, momentum: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            momentum,
            weight_decay,
            momentum_buffers: Vec::new(),
        }
    }
}

impl Optimizer for SGD {
    fn step(&mut self, mut parameters: Vec<&mut Tensor>) {
        if self.momentum_buffers.len() != parameters.len() {
            self.momentum_buffers = vec![None; parameters.len()];
        }

        for (i, param) in parameters.iter_mut().enumerate() {
            if let Some(ref grad) = param.grad {
                let mut d_p = grad.data.clone();

                if self.weight_decay != 0.0 {
                    for j in 0..d_p.len() {
                        d_p[j] += self.weight_decay * param.data[j];
                    }
                }

                if self.momentum != 0.0 {
                    if let Some(ref mut buf) = self.momentum_buffers[i] {
                        for j in 0..buf.data.len() {
                            buf.data[j] = self.momentum * buf.data[j] + d_p[j];
                        }
                        d_p = buf.data.clone();
                    } else {
                        let buf = Tensor::new(d_p.clone(), grad.shape.clone());
                        self.momentum_buffers[i] = Some(buf);
                        d_p = self.momentum_buffers[i].as_ref().unwrap().data.clone();
                    }
                }

                for j in 0..param.data.len() {
                    param.data[j] -= self.lr * d_p[j];
                }
            }
        }
    }
}

pub struct Adam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    step_count: usize,
    exp_avg: Vec<Option<Tensor>>,
    exp_avg_sq: Vec<Option<Tensor>>,
}

impl Adam {
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            step_count: 0,
            exp_avg: Vec::new(),
            exp_avg_sq: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub fn new_with_params(
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> Self {
        Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step_count: 0,
            exp_avg: Vec::new(),
            exp_avg_sq: Vec::new(),
        }
    }
}

impl Optimizer for Adam {
    fn step(&mut self, mut parameters: Vec<&mut Tensor>) {
        self.step_count += 1;

        if self.exp_avg.len() != parameters.len() {
            self.exp_avg = vec![None; parameters.len()];
            self.exp_avg_sq = vec![None; parameters.len()];
        }

        for (i, param) in parameters.iter_mut().enumerate() {
            if let Some(ref grad) = param.grad {
                let mut grad_data = grad.data.clone();

                if self.weight_decay != 0.0 {
                    for j in 0..grad_data.len() {
                        grad_data[j] += self.weight_decay * param.data[j];
                    }
                }

                if self.exp_avg[i].is_none() {
                    self.exp_avg[i] = Some(Tensor::zeros(param.shape.clone()));
                    self.exp_avg_sq[i] = Some(Tensor::zeros(param.shape.clone()));
                }

                let exp_avg = self.exp_avg[i].as_mut().unwrap();
                let exp_avg_sq = self.exp_avg_sq[i].as_mut().unwrap();

                for j in 0..param.data.len() {
                    exp_avg.data[j] = self.beta1 * exp_avg.data[j] + (1.0 - self.beta1) * grad_data[j];
                    exp_avg_sq.data[j] = self.beta2 * exp_avg_sq.data[j] 
                        + (1.0 - self.beta2) * grad_data[j] * grad_data[j];

                    let bias_correction1 = 1.0 - self.beta1.powi(self.step_count as i32);
                    let bias_correction2 = 1.0 - self.beta2.powi(self.step_count as i32);

                    let corrected_exp_avg = exp_avg.data[j] / bias_correction1;
                    let corrected_exp_avg_sq = exp_avg_sq.data[j] / bias_correction2;

                    param.data[j] -= self.lr * corrected_exp_avg 
                        / (corrected_exp_avg_sq.sqrt() + self.eps);
                }
            }
        }
    }
}