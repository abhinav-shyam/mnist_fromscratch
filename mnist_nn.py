import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# DATA PREPROCESSING
def load_and_preprocess_data(csv_path, train_split=0.8):
    """
    Load and preprocess MNIST data from CSV file

    Parameters:
    csv_path : str
        Path to MNIST CSV file
    train_split : float
        Fraction of data to use for training

    Returns:
    tuple: (X_train, Y_train, X_val, Y_val)
    """
    print(f"Loading data from: {csv_path}")

    # Load data
    data = pd.read_csv(csv_path)
    print(f"Data loaded. Shape: {data.shape}")

    # Convert to numpy and shuffle
    data = np.array(data)
    np.random.shuffle(data)

    # Split into train and validation
    m = data.shape[0]
    split_idx = int(train_split * m)
    train_data = data[:split_idx, :]
    val_data = data[split_idx:, :]

    # Extract features (X) and labels (Y)
    X_train = train_data[:, 1:].T
    Y_train = train_data[:, 0]
    X_val = val_data[:, 1:].T
    Y_val = val_data[:, 0]

    # Normalize pixel values to [0, 1]
    X_train = X_train / 255.0
    X_val = X_val / 255.0

    print(f"Training samples: {X_train.shape[1]}")
    print(f"Validation samples: {X_val.shape[1]}")
    print(f"Features: {X_train.shape[0]}")
    print(f"Classes: {len(np.unique(Y_train))}")

    return X_train, Y_train, X_val, Y_val

# NEURAL NETWORK PARAMETERS
def initialize_parameters():
    """
    Initialize weights and biases using Xavier initialization
    Architecture: 784 -> 10 -> 10
    """
    W1 = np.random.randn(10, 784) * np.sqrt(1.0 / 784)  # Hidden layer weights
    B1 = np.zeros((10, 1))  # Hidden layer biases
    W2 = np.random.randn(10, 10) * np.sqrt(1.0 / 10)  # Output layer weights
    B2 = np.zeros((10, 1))  # Output layer biases

    return W1, B1, W2, B2


# ACTIVATION FUNCTIONS
def ReLU(Z):
    """ReLU activation function"""
    return np.maximum(0, Z)

def ReLU_derivative(Z):
    """Derivative of ReLU activation function"""
    return Z > 0

def softmax(Z):
    """Softmax activation function"""
    return np.exp(Z) / np.sum(np.exp(Z), axis=0)



# FORWARD PROPAGATION
def forward_propagation(W1, B1, W2, B2, X):
    """
    Perform forward propagation

    Parameters:
    W1, B1, W2, B2 : ndarray
        Network parameters
    X : ndarray
        Input data of shape (784, m)

    Returns:
    tuple: (Z1, A1, Z2, A2) - pre-activations and activations
    """
    Z1 = W1 @ X + B1  # Hidden layer pre-activation
    A1 = ReLU(Z1)  # Hidden layer activation
    Z2 = W2 @ A1 + B2  # Output layer pre-activation
    A2 = softmax(Z2)  # Output layer activation (probabilities)

    return Z1, A1, Z2, A2


# UTILITY FUNCTIONS
def one_hot_encode(Y, num_classes=10):
    """
    One-hot encode labels

    Parameters:
    Y : ndarray
        Labels of shape (m,)

    Returns:
    ndarray: One-hot encoded labels of shape (10, m)
    """
    m = Y.shape[0]
    one_hot = np.zeros((num_classes, m))
    one_hot[Y, np.arange(m)] = 1
    return one_hot

def get_predictions(A2):
    """
    Get predictions from softmax output

    Parameters:
    A2 : ndarray
        Softmax probabilities of shape (10, m)

    Returns:
    ndarray: Predicted class labels of shape (m,)
    """
    return np.argmax(A2, axis=0)

def get_accuracy(predictions, Y):
    """
    Calculate accuracy

    Parameters:
    predictions : ndarray
        Predicted labels
    Y : ndarray
        True labels

    Returns:
    float: Accuracy as a fraction
    """
    return np.sum(predictions == Y) / Y.size

def get_loss(A2, Y):
    """
    Compute cross-entropy loss

    Parameters:
    A2 : ndarray
        Softmax probabilities
    Y : ndarray
        True labels

    Returns:
    float: Cross-entropy loss
    """
    m = Y.shape[0]
    one_hot_Y = one_hot_encode(Y)

    # Avoid log(0) by adding small epsilon
    epsilon = 1e-15
    A2_clipped = np.clip(A2, epsilon, 1 - epsilon)

    # Cross-entropy loss
    loss = -np.sum(one_hot_Y * np.log(A2_clipped)) / m
    return loss


# BACKWARD PROPAGATION
def backward_propagation(W1, B1, W2, B2, Z1, A1, Z2, A2, X, Y):
    """
    Perform backward propagation to compute gradients

    Parameters:
    W1, B1, W2, B2 : ndarray
        Network parameters
    Z1, A1, Z2, A2 : ndarray
        Forward propagation outputs
    X : ndarray
        Input data
    Y : ndarray
        True labels

    Returns:
    tuple: (dW1, dB1, dW2, dB2) - gradients
    """
    m = X.shape[1]  # Number of examples
    one_hot_Y = one_hot_encode(Y)

    # Output layer gradients
    dZ2 = A2 - one_hot_Y
    dW2 = (1 / m) * dZ2 @ A1.T
    dB2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

    # Hidden layer gradients
    dZ1 = W2.T @ dZ2 * ReLU_derivative(Z1)
    dW1 = (1 / m) * dZ1 @ X.T
    dB1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

    return dW1, dB1, dW2, dB2


# PARAMETER UPDATES
def update_parameters(W1, B1, W2, B2, dW1, dB1, dW2, dB2, learning_rate):
    """
    Update parameters using gradient descent

    Parameters:
    W1, B1, W2, B2 : ndarray
        Current parameters
    dW1, dB1, dW2, dB2 : ndarray
        Gradients
    learning_rate : float
        Learning rate

    Returns:
    tuple: Updated parameters (W1, B1, W2, B2)
    """
    W1 = W1 - learning_rate * dW1
    W2 = W2 - learning_rate * dW2
    B1 = B1 - learning_rate * dB1
    B2 = B2 - learning_rate * dB2

    return W1, B1, W2, B2


# TRAINING FUNCTION
def train_network(X_train, Y_train, X_val, Y_val, alpha=0.1, iterations=1000, print_every=50):
    """
    Train the neural network

    Parameters:
    X_train, Y_train : ndarray
        Training data and labels
    X_val, Y_val : ndarray
        Validation data and labels
    alpha : float
        Learning rate
    iterations : int
        Number of training iterations
    print_every : int
        Print progress every N iterations

    Returns:
    tuple: (W1, B1, W2, B2, train_losses, train_accuracies, val_accuracies)
    """
    print(f"   Training Configuration:")
    print(f"   Learning rate: {alpha}")
    print(f"   Iterations: {iterations}")
    print(f"   Architecture: 784 → 10 → 10")
    print("-" * 50)

    # Initialize parameters
    W1, B1, W2, B2 = initialize_parameters()

    # Tracking lists
    train_losses = []
    train_accuracies = []
    val_accuracies = []

    # Training loop
    for i in range(iterations):
        # Forward propagation on training data
        Z1, A1, Z2, A2 = forward_propagation(W1, B1, W2, B2, X_train)

        # Compute training metrics
        loss = get_loss(A2, Y_train)
        train_losses.append(loss)

        preds = get_predictions(A2)
        train_acc = get_accuracy(preds, Y_train)
        train_accuracies.append(train_acc)

        # Backward propagation and parameter update
        dW1, dB1, dW2, dB2 = backward_propagation(W1, B1, W2, B2, Z1, A1, Z2, A2, X_train, Y_train)
        W1, B1, W2, B2 = update_parameters(W1, B1, W2, B2, dW1, dB1, dW2, dB2, alpha)

        # Validation evaluation and progress printing
        if i % print_every == 0:
            Z1_val, A1_val, Z2_val, A2_val = forward_propagation(W1, B1, W2, B2, X_val)
            val_preds = get_predictions(A2_val)
            val_acc = get_accuracy(val_preds, Y_val)
            val_accuracies.append(val_acc)

            print(f"Epoch {i:4d}: Loss={loss:.4f}, Train Acc={train_acc:.3f}, Val Acc={val_acc:.3f}")

    print(f"\nTraining completed!")
    print(f"Final Training Accuracy: {train_accuracies[-1]:.3f} ({train_accuracies[-1] * 100:.1f}%)")
    print(f"Final Validation Accuracy: {val_accuracies[-1]:.3f} ({val_accuracies[-1] * 100:.1f}%)")

    return W1, B1, W2, B2, train_losses, train_accuracies, val_accuracies


# VISUALIZATION
def plot_training_metrics(train_losses, train_accuracies, val_accuracies, save_path=None):
    """
    Plot training metrics: loss and accuracies vs epochs

    Parameters:
    train_losses : list
        Training losses
    train_accuracies : list
        Training accuracies
    val_accuracies : list
        Validation accuracies
    save_path : str, optional
        Path to save the plot
    """
    # Create epoch arrays
    train_epochs = range(len(train_losses))
    val_epochs = range(0, len(train_losses), len(train_losses) // len(val_accuracies))

    # Create subplots
    plt.figure(figsize=(15, 5))

    # Plot 1: Training Loss
    plt.subplot(1, 2, 1)
    plt.plot(train_epochs, train_losses, 'b-', linewidth=2)
    plt.title('Training Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Cross-Entropy Loss')
    plt.grid(True, alpha=0.3)

    # Plot 2: Accuracies
    plt.subplot(1, 2, 2)
    plt.plot(train_epochs, train_accuracies, 'g-', linewidth=2, label='Training Accuracy')
    plt.plot(val_epochs, val_accuracies, 'r-', linewidth=2, marker='o', markersize=4, label='Validation Accuracy')
    plt.title('Model Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training plots saved to: {save_path}")

    plt.show()


# MODEL SAVING/LOADING
def save_model(W1, B1, W2, B2, filepath):
    """
    Save model parameters to .npz file

    Parameters:
    W1, B1, W2, B2 : ndarray
        Model parameters
    filepath : str
        Path to save the model (should end with .npz)
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    np.savez(filepath, W1=W1, B1=B1, W2=W2, B2=B2)
    print(f"Model saved to: {filepath}")


def load_model(filepath):
    """
    Load model parameters from .npz file

    Parameters:
    filepath : str
        Path to load the model from

    Returns:
    tuple: (W1, B1, W2, B2) loaded parameters
    """
    try:
        data = np.load(filepath)
        W1, B1, W2, B2 = data['W1'], data['B1'], data['W2'], data['B2']
        print(f"Model loaded from: {filepath}")
        return W1, B1, W2, B2
    except FileNotFoundError:
        print(f"Could not find model file: {filepath}")
        return None


def make_predictions(W1, B1, W2, B2, X):
    """
    Make predictions using trained model

    Parameters:
    W1, B1, W2, B2 : ndarray
        Trained model parameters
    X : ndarray
        Input data

    Returns:
    ndarray: Predicted class labels
    """
    _, _, _, A2 = forward_propagation(W1, B1, W2, B2, X)
    return get_predictions(A2)
