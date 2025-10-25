"""
This script will:
1. Load and preprocess MNIST data
2. Train a neural network from scratch
3. Plot training results
4. Save the trained model
"""

import os
from mnist_nn import (
    load_and_preprocess_data,
    train_network,
    plot_training_metrics,
    save_model
)


def main():
    """Main training function"""

    print("MNIST Neural Network Training")
    print("=" * 50)

    # Configuration
    DATA_PATH = 'data/mnist_train.csv'
    RESULTS_DIR = 'results'
    MODEL_PATH = os.path.join(RESULTS_DIR, 'trained_model.npz')
    PLOT_PATH = os.path.join(RESULTS_DIR, 'training_plots.png')

    # Training hyperparameters
    LEARNING_RATE = 0.1
    ITERATIONS = 1000
    PRINT_EVERY = 50

    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Step 1: Load and preprocess data
    print("Loading and preprocessing data...")
    try:
        X_train, Y_train, X_val, Y_val = load_and_preprocess_data(DATA_PATH)
    except FileNotFoundError:
        print(f"Could not find {DATA_PATH}")
        print("Please make sure mnist_train.csv is in the data/ directory")
        return
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    print(f"   Data loaded successfully!")
    print(f"   Training samples: {X_train.shape[1]}")
    print(f"   Validation samples: {X_val.shape[1]}")
    print(f"   Input features: {X_train.shape[0]}")

    # Step 2: Train the neural network
    print(f"\nStarting training...")
    print(f"   Learning rate: {LEARNING_RATE}")
    print(f"   Iterations: {ITERATIONS}")

    try:
        results = train_network(
            X_train, Y_train, X_val, Y_val,
            alpha=LEARNING_RATE,
            iterations=ITERATIONS,
            print_every=PRINT_EVERY
        )
        W1, B1, W2, B2, train_losses, train_accuracies, val_accuracies = results

    except KeyboardInterrupt:
        print("\n⏹Training interrupted by user")
        return
    except Exception as e:
        print(f"Error during training: {e}")
        return

    # Step 3: Plot and save results
    print(f"\nGenerating training plots...")
    try:
        plot_training_metrics(train_losses, train_accuracies, val_accuracies, save_path=PLOT_PATH)
    except Exception as e:
        print(f"Could not save plots: {e}")

    # Step 4: Save the trained model
    print(f"\nSaving trained model...")
    try:
        save_model(W1, B1, W2, B2, MODEL_PATH)
    except Exception as e:
        print(f"Could not save model: {e}")

    # Step 5: Final summary
    print(f"\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"   Final Results:")
    print(f"   Training Accuracy:   {train_accuracies[-1]:.3f} ({train_accuracies[-1] * 100:.1f}%)")
    print(f"   Validation Accuracy: {val_accuracies[-1]:.3f} ({val_accuracies[-1] * 100:.1f}%)")
    print(f"   Final Loss:          {train_losses[-1]:.4f}")

    print(f"\nFiles Created:")
    print(f"   Model:  {MODEL_PATH}")
    print(f"   Plots:  {PLOT_PATH}")

    print("=" * 60)


if __name__ == "__main__":
    main()
