#!/usr/bin/env python3
"""02_preprocessing.py - Tiền xử lý và trích xuất đặc trưng"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import cifar10
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pickle
import os

def preprocess_data(n_samples=10000, n_components=50):
    """Pipeline tiền xử lý"""
    print("="*70)
    print("PREPROCESSING PIPELINE")
    print("="*70)
    
    print("\n[1/5] Loading CIFAR-10...")
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()
    
    X = X_test[:n_samples]
    y = y_test[:n_samples].flatten()
    print(f"  Using {n_samples} test images")
    
    print("\n[2/5] Normalizing pixels [0,255] -> [0,1]...")
    X_norm = X.astype('float32') / 255.0
    
    print("\n[3/5] Flattening (32,32,3) -> (3072,)...")
    X_flat = X_norm.reshape(n_samples, -1)
    print(f"  Shape: {X_flat.shape}")
    
    print(f"\n[4/5] Applying PCA ({n_components} components)...")
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_flat)
    var = pca.explained_variance_ratio_.sum()
    print(f"  Variance explained: {var:.2%}")
    
    print("\n[5/5] StandardScaler...")
    scaler = StandardScaler()
    X_final = scaler.fit_transform(X_pca)
    print(f"  Mean: {X_final.mean():.6f}, Std: {X_final.std():.6f}")
    
    # Plot PCA variance
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.bar(range(1, n_components+1), pca.explained_variance_ratio_)
    plt.xlabel('Component')
    plt.ylabel('Variance Ratio')
    plt.title('PCA Individual Variance')
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, n_components+1), np.cumsum(pca.explained_variance_ratio_))
    plt.axhline(0.9, color='r', linestyle='--', label='90%')
    plt.xlabel('Components')
    plt.ylabel('Cumulative Variance')
    plt.title('PCA Cumulative Variance')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('results/figures/pca_variance.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: results/figures/pca_variance.png")
    plt.close()
    
    # Save
    data = {'X': X_final, 'y': y, 'pca': pca, 'scaler': scaler}
    with open('results/models/preprocessed_data.pkl', 'wb') as f:
        pickle.dump(data, f)
    print("✓ Saved: results/models/preprocessed_data.pkl")
    
    print("\n" + "="*70)
    print("PREPROCESSING COMPLETED!")
    print("="*70 + "\n")
    
    return X_final, y, pca, scaler

if __name__ == "__main__":
    preprocess_data()
