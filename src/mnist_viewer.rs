use crate::tensor::Tensor;
use std::fs::File;
use std::io::{BufReader, Read};
use byteorder::{BigEndian, ReadBytesExt};

pub struct MNISTViewer {
    images: Vec<Vec<u8>>,
    labels: Vec<u8>,
    width: usize,
    height: usize,
}

impl MNISTViewer {
    pub fn new(images_path: &str, labels_path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let (images, width, height) = Self::load_images(images_path)?;
        let labels = Self::load_labels(labels_path)?;
        
        Ok(MNISTViewer {
            images,
            labels,
            width,
            height,
        })
    }
    
    fn load_images(path: &str) -> Result<(Vec<Vec<u8>>, usize, usize), Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        
        let magic = reader.read_u32::<BigEndian>()?;
        if magic != 2051 {
            return Err("Invalid MNIST images file".into());
        }
        
        let num_images = reader.read_u32::<BigEndian>()? as usize;
        let rows = reader.read_u32::<BigEndian>()? as usize;
        let cols = reader.read_u32::<BigEndian>()? as usize;
        
        println!("載入 {} 張圖片，尺寸: {}x{}", num_images, rows, cols);
        
        let mut all_images = Vec::new();
        let image_size = rows * cols;
        
        for _ in 0..num_images {
            let mut image = vec![0u8; image_size];
            reader.read_exact(&mut image)?;
            all_images.push(image);
        }
        
        Ok((all_images, cols, rows))
    }
    
    fn load_labels(path: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        
        let magic = reader.read_u32::<BigEndian>()?;
        if magic != 2049 {
            return Err("Invalid MNIST labels file".into());
        }
        
        let num_labels = reader.read_u32::<BigEndian>()? as usize;
        println!("載入 {} 個標籤", num_labels);
        
        let mut labels = vec![0u8; num_labels];
        reader.read_exact(&mut labels)?;
        
        Ok(labels)
    }
    
    pub fn display_image(&self, index: usize) -> Result<(), Box<dyn std::error::Error>> {
        if index >= self.images.len() {
            return Err("Index out of range".into());
        }
        
        let image = &self.images[index];
        let label = self.labels[index];
        
        println!("\n=== 第 {} 張圖片 ===", index + 1);
        println!("真實標籤: {}", label);
        println!("圖片顯示 (28x28 像素):");
        println!("{}",  "─".repeat(30));
        
        for row in 0..self.height {
            print!("│");
            for col in 0..self.width {
                let pixel = image[row * self.width + col];
                let char = match pixel {
                    0..=160 => ' ',      // 黑色背景
                    161..=180 => '.',    // 很淡的灰色
                    181..=200 => ':',   // 淡灰色
                    201..=220 => '▓',   // 中等灰色
                    221..=255 => '█',   // 深色/白色筆觸
                };
                print!("{}", char);
            }
            println!("│");
        }
        println!("{}",  "─".repeat(30));
        
        Ok(())
    }
    
    pub fn get_image_as_tensor(&self, index: usize) -> Result<Tensor, Box<dyn std::error::Error>> {
        if index >= self.images.len() {
            return Err("Index out of range".into());
        }
        
        let image = &self.images[index];
        let normalized: Vec<f32> = image.iter()
            .map(|&pixel| pixel as f32 / 255.0)
            .collect();
        
        Ok(Tensor::new(normalized, vec![1, 784]))
    }
    
    pub fn get_label(&self, index: usize) -> Option<u8> {
        self.labels.get(index).copied()
    }
    
    pub fn len(&self) -> usize {
        self.images.len()
    }
    
    pub fn interactive_test(&self, model: &mut crate::model::DigitClassifier) -> Result<(), Box<dyn std::error::Error>> {
        println!("\n=== 互動式數字識別測試 ===");
        println!("資料集包含 {} 張圖片", self.len());
        
        loop {
            println!("\n輸入圖片編號 (1-{}) 或 'q' 退出:", self.len());
            println!("推薦測試: 1, 100, 500, 1000, 5000");
            
            let mut input = String::new();
            std::io::stdin().read_line(&mut input).unwrap();
            let input = input.trim();
            
            if input == "q" || input == "quit" {
                println!("退出測試");
                break;
            }
            
            match input.parse::<usize>() {
                Ok(num) if num >= 1 && num <= self.len() => {
                    let index = num - 1;
                    
                    // 顯示圖片
                    self.display_image(index)?;
                    
                    // 進行預測
                    let image_tensor = self.get_image_as_tensor(index)?;
                    let logits = model.forward(&image_tensor);
                    
                    // 找出預測結果
                    let mut max_prob = logits.data[0];
                    let mut predicted = 0;
                    for i in 1..10 {
                        if logits.data[i] > max_prob {
                            max_prob = logits.data[i];
                            predicted = i;
                        }
                    }
                    
                    // 計算 softmax 概率
                    let mut exp_sum = 0.0;
                    let mut exp_logits = vec![0.0; 10];
                    for i in 0..10 {
                        exp_logits[i] = logits.data[i].exp();
                        exp_sum += exp_logits[i];
                    }
                    
                    println!("\n🤖 AI 預測結果:");
                    println!("預測數字: {} (信心度: {:.1}%)", predicted, exp_logits[predicted] / exp_sum * 100.0);
                    
                    println!("\n各數字的預測機率:");
                    for i in 0..10 {
                        let prob = exp_logits[i] / exp_sum * 100.0;
                        let bar_len = (prob / 5.0) as usize;  // 每5%一個字符
                        let bar = "█".repeat(bar_len);
                        println!("  {}: {:5.1}% {}", i, prob, bar);
                    }
                    
                    let actual_label = self.get_label(index).unwrap();
                    let is_correct = predicted == actual_label as usize;
                    
                    println!("\n📊 結果對比:");
                    println!("真實標籤: {}", actual_label);
                    println!("AI 預測:  {}", predicted);
                    println!("預測結果: {}", if is_correct { "✅ 正確" } else { "❌ 錯誤" });
                    
                } 
                _ => {
                    println!("無效輸入，請輸入 1-{} 之間的數字", self.len());
                }
            }
        }
        
        Ok(())
    }
}