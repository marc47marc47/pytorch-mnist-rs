mod tensor;
mod nn;
mod loss;
mod autograd;
mod optim;
mod model;
mod dataset;
mod mnist_viewer;

use model::DigitClassifier;
use dataset::{MNISTDataset, DataLoader};
use optim::{Optimizer, SGD, Adam};
use loss::{softmax_cross_entropy_with_logits, accuracy};
use mnist_viewer::MNISTViewer;
use clap::Parser;
use std::path::Path;

#[derive(Parser, Debug)]
#[command(name = "pytorch-rs")]
#[command(about = "A PyTorch-like neural network framework in Rust")]
struct Args {
    /// Number of training epochs
    #[arg(short, long, default_value_t = 50)]
    epochs: usize,
    
    /// Learning rate for optimizer
    #[arg(short, long, default_value_t = 0.01)]
    learning_rate: f32,
    
    /// Batch size for training
    #[arg(short, long, default_value_t = 32)]
    batch_size: usize,
    
    /// Test batch size
    #[arg(long, default_value_t = 100)]
    test_batch_size: usize,
    
    /// Optimizer type (sgd or adam)
    #[arg(short, long, default_value = "sgd")]
    optimizer: String,
    
    /// Hidden layer 1 size
    #[arg(long, default_value_t = 128)]
    hidden1: usize,
    
    /// Hidden layer 2 size
    #[arg(long, default_value_t = 64)]
    hidden2: usize,
    
    /// Enable verbose output
    #[arg(short, long)]
    verbose: bool,
    
    /// Validation frequency (every N epochs)
    #[arg(long, default_value_t = 2)]
    val_freq: usize,
    
    /// Path to save model checkpoint
    #[arg(long)]
    save_model: Option<String>,
    
    /// Path to load model checkpoint from
    #[arg(long)]
    load_model: Option<String>,
    
    /// Save checkpoint every N epochs
    #[arg(long, default_value_t = 10)]
    save_freq: usize,
    
    /// Enable interactive image testing mode
    #[arg(long)]
    interactive_test: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    
    println!("PyTorch-RS: Simple Neural Network for Digit Classification");
    if args.verbose {
        println!("Configuration:");
        println!("  Epochs: {}", args.epochs);
        println!("  Learning Rate: {}", args.learning_rate);
        println!("  Batch Size: {}", args.batch_size);
        println!("  Test Batch Size: {}", args.test_batch_size);
        println!("  Optimizer: {}", args.optimizer);
        println!("  Hidden Layer 1: {}", args.hidden1);
        println!("  Hidden Layer 2: {}", args.hidden2);
        println!("  Validation Frequency: every {} epochs", args.val_freq);
    }
    
    println!("Loading dataset...");
    let train_dataset = MNISTDataset::load_from_files("data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte")?;
    let test_dataset = MNISTDataset::load_from_files("data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte")?;
    
    println!("Train dataset size: {}", train_dataset.len());
    println!("Test dataset size: {}", test_dataset.len());
    
    let mut train_loader = DataLoader::new(train_dataset, args.batch_size, true);
    let mut test_loader = DataLoader::new(test_dataset, args.test_batch_size, false);
    
    // 模型初始化或載入
    let (mut model, start_epoch, checkpoint_info) = if let Some(ref load_path) = args.load_model {
        if Path::new(load_path).exists() {
            let (model, info) = DigitClassifier::load_checkpoint(load_path)?;
            (model, info.epoch + 1, Some(info))
        } else {
            println!("警告: 檢查點文件 {} 不存在，創建新模型", load_path);
            (DigitClassifier::new_with_sizes(args.hidden1, args.hidden2), 0, None)
        }
    } else {
        (DigitClassifier::new_with_sizes(args.hidden1, args.hidden2), 0, None)
    };
    
    if let Some(ref info) = checkpoint_info {
        println!("從檢查點繼續訓練: Epoch {}, 前次準確度: {:.2}%", info.epoch, info.accuracy * 100.0);
    }
    
    // Create optimizer based on args
    let mut optimizer: Box<dyn Optimizer> = match args.optimizer.to_lowercase().as_str() {
        "adam" => Box::new(Adam::new(args.learning_rate)),
        "sgd" | _ => Box::new(SGD::new(args.learning_rate)),
    };
    
    let num_epochs = args.epochs;
    
    println!("Starting training...");
    
    // 創建 models 目錄
    std::fs::create_dir_all("models").ok();
    
    for epoch in start_epoch..(start_epoch + num_epochs) {
        train_loader.reset();
        let mut epoch_loss = 0.0;
        let mut epoch_accuracy = 0.0;
        let mut num_batches = 0;
        
        while let Some((batch_images, batch_labels)) = train_loader.next_batch() {
            model.zero_grad();
            
            let logits = model.backward(&batch_images, &batch_labels);
            let loss = softmax_cross_entropy_with_logits(&logits, &batch_labels);
            let acc = accuracy(&logits, &batch_labels);
            
            let parameters = model.parameters();
            optimizer.step(parameters);
            
            epoch_loss += loss.data[0];
            epoch_accuracy += acc;
            num_batches += 1;
            
            if args.verbose && num_batches % 50 == 0 {
                println!("  Batch {}: Loss = {:.4}, Accuracy = {:.2}%", 
                         num_batches, loss.data[0], acc * 100.0);
            }
        }
        
        let avg_loss = epoch_loss / num_batches as f32;
        let avg_accuracy = epoch_accuracy / num_batches as f32;
        
        println!("Epoch {}/{}: Loss = {:.4}, Accuracy = {:.2}%", 
                 epoch + 1, start_epoch + num_epochs, avg_loss, avg_accuracy * 100.0);
        
        // 保存檢查點
        if let Some(ref save_path) = args.save_model {
            if (epoch + 1) % args.save_freq == 0 {
                let checkpoint_path = format!("{}_epoch_{}.json", save_path, epoch + 1);
                if let Err(e) = model.save_checkpoint(&checkpoint_path, epoch + 1, avg_loss, avg_accuracy) {
                    eprintln!("警告: 保存檢查點失敗: {}", e);
                }
            }
        }
        
        if (epoch + 1) % args.val_freq == 0 {
            println!("Running validation...");
            let (val_loss, val_accuracy) = evaluate(&mut model, &mut test_loader);
            println!("Validation: Loss = {:.4}, Accuracy = {:.2}%", 
                     val_loss, val_accuracy * 100.0);
        }
    }
    
    println!("\nFinal evaluation on test set:");
    let (test_loss, test_accuracy) = evaluate(&mut model, &mut test_loader);
    println!("Test: Loss = {:.4}, Accuracy = {:.2}%", test_loss, test_accuracy * 100.0);
    
    // 保存最終模型
    if let Some(ref save_path) = args.save_model {
        let final_path = format!("{}_final.json", save_path);
        if let Err(e) = model.save_checkpoint(&final_path, start_epoch + num_epochs, test_loss, test_accuracy) {
            eprintln!("警告: 保存最終模型失敗: {}", e);
        }
        
        // 也保存一個簡單的模型文件（只有權重，不包含訓練信息）
        let simple_path = format!("{}_model.json", save_path);
        if let Err(e) = model.save(&simple_path) {
            eprintln!("警告: 保存模型失敗: {}", e);
        }
    }
    
    // 互動測試模式
    if args.interactive_test {
        println!("\n🔍 啟動互動式圖片測試模式...");
        match MNISTViewer::new("data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte") {
            Ok(viewer) => {
                if let Err(e) = viewer.interactive_test(&mut model) {
                    eprintln!("互動測試失敗: {}", e);
                }
            }
            Err(e) => {
                eprintln!("無法載入 MNIST 測試資料: {}", e);
                eprintln!("提示: 請確保 data/ 目錄下有正確的 MNIST 檔案");
            }
        }
    }
    
    Ok(())
}

fn evaluate(model: &mut DigitClassifier, test_loader: &mut DataLoader) -> (f32, f32) {
    test_loader.reset();
    let mut total_loss = 0.0;
    let mut total_accuracy = 0.0;
    let mut num_batches = 0;
    
    while let Some((batch_images, batch_labels)) = test_loader.next_batch() {
        let logits = model.forward(&batch_images);
        let loss = softmax_cross_entropy_with_logits(&logits, &batch_labels);
        let acc = accuracy(&logits, &batch_labels);
        
        total_loss += loss.data[0];
        total_accuracy += acc;
        num_batches += 1;
    }
    
    let avg_loss = total_loss / num_batches as f32;
    let avg_accuracy = total_accuracy / num_batches as f32;
    
    (avg_loss, avg_accuracy)
}
