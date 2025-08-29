use crate::tensor::Tensor;
use std::fs::File;
use std::io::{Read, BufReader};
use byteorder::{BigEndian, ReadBytesExt};
use std::path::Path;

pub struct MNISTDataset {
    pub images: Tensor,
    pub labels: Tensor,
}

impl MNISTDataset {
    pub fn load_from_files(images_path: &str, labels_path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let images = load_mnist_images(images_path)?;
        let labels = load_mnist_labels(labels_path)?;
        
        Ok(MNISTDataset { images, labels })
    }

    pub fn len(&self) -> usize {
        self.images.shape[0]
    }

    pub fn get_batch(&self, indices: &[usize]) -> (Tensor, Tensor) {
        let batch_size = indices.len();
        let image_size = 784; // 28 * 28
        
        let mut batch_images = vec![0.0; batch_size * image_size];
        let mut batch_labels = vec![0.0; batch_size];
        
        for (i, &idx) in indices.iter().enumerate() {
            // Copy image
            let start_idx = idx * image_size;
            let end_idx = start_idx + image_size;
            let batch_start = i * image_size;
            let batch_end = batch_start + image_size;
            
            batch_images[batch_start..batch_end].copy_from_slice(&self.images.data[start_idx..end_idx]);
            batch_labels[i] = self.labels.data[idx];
        }
        
        let images_tensor = Tensor::new(batch_images, vec![batch_size, image_size]);
        let labels_tensor = Tensor::new(batch_labels, vec![batch_size]);
        
        (images_tensor, labels_tensor)
    }
}

fn load_mnist_images(path: &str) -> Result<Tensor, Box<dyn std::error::Error>> {
    if !Path::new(path).exists() {
        println!("MNIST image files not found, creating dummy dataset for testing...");
        return create_dummy_mnist_images();
    }
    
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    
    let magic = reader.read_u32::<BigEndian>()?;
    if magic != 2051 {
        return Err("Invalid MNIST images file".into());
    }
    
    let num_images = reader.read_u32::<BigEndian>()? as usize;
    let rows = reader.read_u32::<BigEndian>()? as usize;
    let cols = reader.read_u32::<BigEndian>()? as usize;
    
    let mut images = vec![0u8; num_images * rows * cols];
    reader.read_exact(&mut images)?;
    
    let normalized_images: Vec<f32> = images.iter()
        .map(|&pixel| pixel as f32 / 255.0)
        .collect();
    
    Ok(Tensor::new(normalized_images, vec![num_images, rows * cols]))
}

fn load_mnist_labels(path: &str) -> Result<Tensor, Box<dyn std::error::Error>> {
    if !Path::new(path).exists() {
        println!("MNIST label files not found, creating dummy labels for testing...");
        return create_dummy_mnist_labels();
    }
    
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    
    let magic = reader.read_u32::<BigEndian>()?;
    if magic != 2049 {
        return Err("Invalid MNIST labels file".into());
    }
    
    let num_labels = reader.read_u32::<BigEndian>()? as usize;
    
    let mut labels = vec![0u8; num_labels];
    reader.read_exact(&mut labels)?;
    
    let float_labels: Vec<f32> = labels.iter().map(|&label| label as f32).collect();
    
    Ok(Tensor::new(float_labels, vec![num_labels]))
}

fn create_dummy_mnist_images() -> Result<Tensor, Box<dyn std::error::Error>> {
    use rand::{thread_rng, Rng};
    
    println!("MNIST image files not found, creating dummy dataset for testing...");
    
    let mut rng = thread_rng();
    let num_samples = 1000;
    let image_size = 784;
    
    let mut images = Vec::with_capacity(num_samples * image_size);
    
    for i in 0..num_samples {
        let digit = i % 10;
        
        for pixel in 0..image_size {
            let row = pixel / 28;
            let col = pixel % 28;
            
            let pixel_value = match digit {
                0 => {
                    if (row >= 8 && row <= 20) && (col >= 8 && col <= 20) {
                        if (row >= 10 && row <= 18) && (col >= 10 && col <= 18) {
                            rng.gen::<f32>() * 0.2
                        } else {
                            0.8 + rng.gen::<f32>() * 0.2
                        }
                    } else {
                        rng.gen::<f32>() * 0.1
                    }
                },
                1 => {
                    if col >= 12 && col <= 16 {
                        0.8 + rng.gen::<f32>() * 0.2
                    } else {
                        rng.gen::<f32>() * 0.1
                    }
                },
                _ => {
                    rng.gen::<f32>()
                }
            };
            
            images.push(pixel_value);
        }
    }
    
    Ok(Tensor::new(images, vec![num_samples, image_size]))
}

fn create_dummy_mnist_labels() -> Result<Tensor, Box<dyn std::error::Error>> {
    println!("MNIST label files not found, creating dummy labels for testing...");
    
    let num_samples = 1000;
    let labels: Vec<f32> = (0..num_samples).map(|i| (i % 10) as f32).collect();
    
    Ok(Tensor::new(labels, vec![num_samples]))
}

pub struct DataLoader {
    pub dataset: MNISTDataset,
    pub batch_size: usize,
    pub shuffle: bool,
    indices: Vec<usize>,
    current_pos: usize,
}

impl DataLoader {
    pub fn new(dataset: MNISTDataset, batch_size: usize, shuffle: bool) -> Self {
        let indices: Vec<usize> = (0..dataset.len()).collect();
        Self {
            dataset,
            batch_size,
            shuffle,
            indices,
            current_pos: 0,
        }
    }

    pub fn reset(&mut self) {
        self.current_pos = 0;
        if self.shuffle {
            use rand::seq::SliceRandom;
            let mut rng = rand::thread_rng();
            self.indices.shuffle(&mut rng);
        }
    }

    pub fn next_batch(&mut self) -> Option<(Tensor, Tensor)> {
        if self.current_pos >= self.indices.len() {
            return None;
        }

        let end_pos = (self.current_pos + self.batch_size).min(self.indices.len());
        let batch_indices = &self.indices[self.current_pos..end_pos];
        
        let batch = self.dataset.get_batch(batch_indices);
        self.current_pos = end_pos;
        
        Some(batch)
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        (self.dataset.len() + self.batch_size - 1) / self.batch_size
    }
}