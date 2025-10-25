# MNIST Neural Network from Scratch

A simple implementation of a neural network built from scratch using NumPy to classify handwritten digits from the MNIST dataset.

## Overview

This project implements a fully-connected neural network without using deep learning frameworks like TensorFlow or PyTorch. 

### Architecture

- **Input Layer**: 784 neurons (28×28 pixel images flattened)
- **Hidden Layer**: 10 neurons with ReLU activation
- **Output Layer**: 10 neurons with Softmax activation (one per digit class)

### Features

- Pure NumPy implementation (no ML frameworks)
- Xavier weight initialization
- Cross-entropy loss function
- Gradient descent optimization
- Training/validation split
- Training visualization (loss and accuracy plots)
- Model saving and loading

## Requirements

```
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0

```

Install dependencies:
```bash
pip install numpy pandas matplotlib
```

## Project Structure

```
.
├── mnist_nn.py          # Core neural network implementation
├── train.py             # Training script
├── data/
│   └── mnist_train.csv  # MNIST training data
    └── mnist_test.csv
└── results/
    ├── trained_model.npz       # Saved model weights (generated)
    └── training_plots.png      # Training visualizations (generated)
```

## Getting Started

### 1. Prepare the Data

Download the MNIST dataset in CSV format and place it in the `data/` directory as `mnist_train.csv`. You can find MNIST CSV files from sources like: Kaggle

## 2. Configuration

You can modify training hyperparameters in `train.py`:

```python
LEARNING_RATE = 0.1      # Learning rate for gradient descent
ITERATIONS = 1000        # Number of training epochs
PRINT_EVERY = 50         # Print progress interval

### 3. Train the Model

Run the training script:

```bash
python train.py
```

This will:
1. Load and preprocess the MNIST data
2. Train the neural network for 1000 iterations
3. Display training progress every 50 epochs
4. Generate training plots
5. Save the trained model

### Training Output

Expected output:
```
MNIST Neural Network Training
==================================================
Loading and preprocessing data...
Data loaded. Shape: (42000, 785)
Training samples: 33600
Validation samples: 8400

Starting training...
Epoch    0: Loss=2.3026, Train Acc=0.098, Val Acc=0.100
Epoch   50: Loss=0.4523, Train Acc=0.875, Val Acc=0.868
...
Training completed!
Final Training Accuracy: 0.921 (92.1%)
Final Validation Accuracy: 0.915 (91.5%)
```


## Using the Trained Model

To use the trained model for predictions:

```python
from mnist_nn import load_model, make_predictions
import numpy as np

# Load trained model
W1, B1, W2, B2 = load_model('results/trained_model.npz')

# Prepare your input (784 features, normalized to [0, 1])
X = np.random.rand(784, 10)  # Example: 10 samples

# Make predictions
predictions = make_predictions(W1, B1, W2, B2, X)
print(predictions)  # Array of predicted digits (0-9)
```

## Module Documentation

### `mnist_nn.py`

Core functions:

- `load_and_preprocess_data()`: Load CSV data and split into train/validation sets
- `initialize_parameters()`: Initialize weights with Xavier initialization
- `forward_propagation()`: Compute network predictions
- `backward_propagation()`: Compute gradients via backpropagation
- `train_network()`: Main training loop
- `save_model()` / `load_model()`: Model persistence
- `make_predictions()`: Generate predictions from trained model

### Activation Functions

- **ReLU**: Hidden layer activation
- **Softmax**: Output layer activation for multi-class classification

### Loss Function

Cross-entropy loss for multi-class classification

## Performance

Typical results after 1000 epochs:
- Training Accuracy: ~92%
- Validation Accuracy: ~91%

Note: This is a simple 2-layer network. Performance can be improved with:
- Deeper architectures
- Convolutional layers
- More hidden units
- Advanced optimizers (Adam, RMSprop)
- Regularization techniques
- Data augmentation



## License

See LICENSE.txt for details.


## References

- [MNIST Database](http://yann.lecun.com/exdb/mnist/)


## Author

Built as an educational resource for understanding neural network fundamentals.

---
