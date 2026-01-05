#!/usr/bin/env python3
"""
01_data_exploration.py
Khảo sát và visualize dataset CIFAR-10
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import cifar10
import os

plt.style.use('seaborn-v0_8-darkgrid')

def create_output_dir():
    """Tạo thư mục output"""
    os.makedirs('results/figures', exist_ok=True)
    os.makedirs('results/models', exist_ok=True)
    os.makedirs('results/tables', exist_ok=True)

def load_and_explore_data():
    """Load và khảo sát dữ liệu"""
    print("="*70)
    print("CIFAR-10 DATASET EXPLORATION")
    print("="*70)
    
    print("\nLoading CIFAR-10...")
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()
    
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    print("\n" + "-"*70)
    print("STATISTICS")
    print("-"*70)
    print(f"Training set:     {X_train.shape}")
    print(f"Test set:         {X_test.shape}")
    print(f"Classes:          {len(class_names)}")
    print(f"Image shape:      {X_train[0].shape}")
    print(f"Pixel range:      [{X_train.min()}, {X_train.max()}]")
    
    print("\n" + "-"*70)
    print("CLASS DISTRIBUTION")
    print("-"*70)
    unique, counts = np.unique(y_train, return_counts=True)
    for class_id, count in zip(unique, counts):
        print(f"{class_names[class_id]:12s}: {count:5d} images")
    
    return X_train, y_train, X_test, y_test, class_names

def visualize_samples(X_train, y_train, class_names):
    """Visualize ảnh mẫu"""
    print("\nGenerating sample images...")
    
    fig, axes = plt.subplots(10, 10, figsize=(16, 16))
    fig.suptitle('CIFAR-10 Samples', fontsize=16, fontweight='bold')
    
    for i in range(10):
        indices = np.where(y_train.flatten() == i)[0]
        np.random.seed(42)
        selected = np.random.choice(indices, 10, replace=False)
        
        for j in range(10):
            axes[i, j].imshow(X_train[selected[j]])
            if j == 0:
                axes[i, j].set_ylabel(class_names[i], fontsize=10, rotation=0, ha='right')
            axes[i, j].axis('off')
    
    plt.tight_layout()
    plt.savefig('results/figures/cifar10_samples.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/figures/cifar10_samples.png")
    plt.close()

def main():
    create_output_dir()
    X_train, y_train, X_test, y_test, class_names = load_and_explore_data()
    visualize_samples(X_train, y_train, class_names)
    
    print("\n" + "="*70)
    print("COMPLETED!")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
