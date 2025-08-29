# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PyTorch-RS is a PyTorch-like neural network framework implemented in Rust for handwritten digit recognition (0-9). It's a learning project that demonstrates core machine learning concepts with a 3-layer fully connected neural network architecture.

## Essential Commands

### Build and Run
```bash
# Debug build
cargo build

# Release build (recommended for training)
cargo build --release

# Run with default parameters
cargo run --release

# Run with custom parameters
cargo run --release -- --epochs 100 --learning-rate 0.001 --batch-size 64 --optimizer adam --hidden1 256 --hidden2 128
```

### Available CLI Parameters
- `--epochs, -e`: Training epochs (default: 50)
- `--learning-rate, -l`: Learning rate (default: 0.01)
- `--batch-size, -b`: Batch size (default: 32)
- `--optimizer, -o`: sgd or adam (default: sgd)
- `--hidden1`: First hidden layer size (default: 128)
- `--hidden2`: Second hidden layer size (default: 64)
- `--val-freq`: Validation frequency in epochs (default: 2)
- `--save-model`: Path to save model
- `--load-model`: Path to load model checkpoint
- `--save-freq`: Save checkpoint every N epochs
- `--verbose, -v`: Verbose output

### Model Persistence
```bash
# Train and save model
cargo run --release -- --epochs 50 --save-model models/my_model --save-freq 10

# Resume training from checkpoint
cargo run --release -- --load-model models/my_model_final.json --epochs 20 --learning-rate 0.005

# Model management
./manage_models.sh list                    # List all saved models
./manage_models.sh best                    # Find best performing model
./manage_models.sh compare model1 model2   # Compare two models
./manage_models.sh test model.json         # Test a specific model
```

### Testing Scripts
```bash
# Quick automated test
./run_test.sh

# Full test with MNIST download
./test.sh

# Training principles validation
./quick_test_principles.sh
./test_principles.sh

# Continue training from checkpoint
./continue_training.sh models/checkpoint.json
```

## Architecture Overview

### Core Neural Network Framework
- **Tensor System** (`tensor.rs`): Basic tensor operations, matrix multiplication, Xavier initialization
- **Neural Network Layers** (`nn.rs`): Linear layers, ReLU activation, with Module trait for composability
- **Automatic Differentiation** (`autograd.rs`): Gradient computation for linear layers, ReLU, and softmax cross-entropy
- **Loss Functions** (`loss.rs`): Softmax cross-entropy and MSE implementations
- **Optimizers** (`optim.rs`): SGD and Adam with momentum/bias correction

### Model Architecture
The `DigitClassifier` in `model.rs` implements a 3-layer fully connected network:
- Input: 784 features (28x28 flattened images)
- Hidden Layer 1: Configurable size (default 128) + ReLU
- Hidden Layer 2: Configurable size (default 64) + ReLU  
- Output: 10 classes (digits 0-9)

### Model Persistence System
Two types of saves are supported:
1. **Checkpoints**: Include training metadata (epoch, loss, accuracy, timestamp) for resuming training
2. **Model files**: Pure model weights for inference

All models are serialized to JSON using serde for cross-platform compatibility.

### Data Pipeline
- `MNISTDataset` loads real MNIST data or creates dummy data for testing
- `DataLoader` handles batching, shuffling, and iteration
- Automatic fallback to dummy dataset when MNIST files are not available

### Training Flow Architecture
1. **Forward pass**: Input → FC1 → ReLU → FC2 → ReLU → FC3 → Logits
2. **Loss computation**: Softmax cross-entropy between logits and targets
3. **Backward pass**: Gradient computation through each layer using chain rule
4. **Parameter updates**: SGD or Adam optimizer updates weights and biases
5. **Validation**: Periodic accuracy evaluation on test set

### Key Design Patterns
- **Module Trait**: Common interface for all neural network layers with `forward()`, `parameters_mut()`, `zero_grad()`
- **Tensor Ownership**: Tensors own their data and gradients, with explicit gradient computation
- **Manual Backpropagation**: Hand-coded gradient functions rather than automatic differentiation graph
- **Serialization**: All components implement `Serialize/Deserialize` for model persistence

### File Structure
- `src/main.rs`: CLI interface, training loop, model management
- `src/model.rs`: DigitClassifier model, save/load functionality
- `src/autograd.rs`: Core backpropagation gradient computations
- `src/dataset.rs`: MNIST loading and dummy data generation
- Results stored in `results/`, models in `models/`, MNIST data in `data/`

### Training Scripts Architecture
- `run_test.sh`: Basic training with result comparison and history tracking
- `test.sh`: Full pipeline with MNIST download and comprehensive testing
- `continue_training.sh`: Resume training from any checkpoint with parameter changes
- `manage_models.sh`: Model management utilities (list, compare, test, cleanup)

The codebase emphasizes educational clarity over performance, with explicit implementations of neural network fundamentals rather than black-box frameworks.