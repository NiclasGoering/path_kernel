# Anti-Grokking Setup

This document describes the anti-grokking training configuration added to support the experimental setup described in the paper.

## Overview

The anti-grokking phenomenon refers to late-stage generalization collapse where test accuracy drops dramatically after maintaining perfect training accuracy. This setup reproduces the experimental conditions from the paper.

## Configuration

The configuration file `configs/antigrokking_mnist.json` contains all the settings needed to reproduce the anti-grokking setup.

### Key Settings

1. **Dataset**: MNIST with 1,000 training samples (100 per class, stratified)
2. **Model**: 3-layer MLP with 200 hidden units per layer
3. **Initialization**: Kaiming Uniform scaled by 8.0
4. **Training**: 
   - Optimizer: AdamW
   - Learning Rate: 1e-3
   - Weight Decay: **0.0** (critical!)
   - Loss: MSE (Mean Squared Error)
   - Batch Size: 200
   - Total Steps: 10,000,000 (10 million steps)
   - Data Type: float64

## Usage

To train with the anti-grokking setup:

```bash
python src/train.py --config configs/antigrokking_mnist.json
```

## What Was Added

### 1. MNIST Dataset Support (`src/data/mnist.py`)
- `MNISTSpec`: Configuration for MNIST dataset
- `MNISTDataset`: Dataset class for MNIST with flattened images
- `make_mnist_splits`: Creates stratified train/test splits (100 samples per class)

### 2. Training Enhancements (`src/train.py`)
- **Dataset Selection**: Support for both modular addition and MNIST datasets
- **Loss Function**: Support for both cross-entropy and MSE loss
- **Data Type**: Support for float32 and float64
- **Steps-based Training**: Support for training by total steps instead of epochs
- **Stability Metrics**: Updated to handle both discrete neighbors (modular addition) and Gaussian noise (MNIST)

### 3. Model Initialization (`src/models/mlp.py`)
- **Init Mode**: Support for both Kaiming Normal and Kaiming Uniform initialization
- **Bias Initialization**: Proper uniform initialization for biases when using uniform mode with scaling

## Metrics Logged

All standard grokking metrics are logged, including:

- **Path Kernel Metrics**: Rank, effective rank, velocity, stability
- **Gate Kernel Metrics**: Rank, effective rank, velocity, stability, geometric stability
- **Hidden Gram Metrics**: Rank, effective rank, velocity, KTA
- **ODE Metrics**: Mobility, bottleneck, coherence, etc.
- **Higher-Order Metrics**: Interaction matrices, alignment, KTA decomposition
- **Grokking Metrics**: 
  - Topological Information Ratio (τ)
  - Shapley decomposition
  - Swap Sensitivity Index
  - Gate Readout Score
  - Gate Separation (Hamming-based)
  - Gate Pattern Kernel Analysis

## Expected Behavior

According to the paper, anti-grokking occurs very late in training (after initial grokking):

1. **Early Training**: Model achieves perfect training accuracy
2. **Grokking Phase**: Test accuracy improves (generalization)
3. **Anti-Grokking Phase**: Test accuracy collapses (drops to ~0.5) while training accuracy remains perfect
4. **Signal**: HTSR metric drops below 2.0, indicating "Correlation Traps" (atypical outlier singular values)

## Notes

- Training for 10 million steps will take a very long time. Consider using a smaller number of steps for initial testing.
- The zero weight decay is critical for observing the collapse.
- Float64 precision is used to match the paper's setup exactly.
- MSE loss with one-hot encoded targets is used instead of cross-entropy.

