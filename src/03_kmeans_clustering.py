#!/usr/bin/env python3
"""03_kmeans_clustering.py - K-Means Clustering"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import pickle

def calculate_purity(y_true, y_pred):
    """Tính Purity"""
    matrix = np.zeros((len(np.unique(y_true)), len(np.unique(y_pred))))
    for i, true_label in enumerate(np.unique(y_true)):
        for j, pred_label in enumerate(np.unique(y_pred)):
            matrix[i, j] = np.sum((y_true == true_label) & (y_pred == pred_label))
    return np.sum(np.max(matrix, axis=0)) / np.sum(matrix)

def find_optimal_k(X, k_range=range(5, 15)):
    """Tìm k tối ưu"""
    print("\n" + "="*70)
    print("FINDING OPTIMAL K")
    print("="*70)
    
    inertias = []
    silhouettes = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X, labels))
        print(f"k={k}: Inertia={kmeans.inertia_:.2f}, Silhouette={silhouettes[-1]:.4f}")
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(k_range, inertias, 'bo-')
    axes[0].set_xlabel('k')
    axes[0].set_ylabel('Inertia')
    axes[0].set_title('Elbow Method')
    axes[0].grid(True)
    
    axes[1].plot(k_range, silhouettes, 'ro-')
    axes[1].set_xlabel('k')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title('Silhouette vs k')
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('results/figures/kmeans_optimal_k.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: results/figures/kmeans_optimal_k.png")
    plt.close()

def run_kmeans(X, y, n_clusters=10):
    """Chạy K-Means"""
    print("\n" + "="*70)
    print("K-MEANS CLUSTERING")
    print("="*70)
    
    print(f"\nFitting K-Means (k={n_clusters})...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    
    print("\nMetrics:")
    print("-"*40)
    silhouette = silhouette_score(X, labels)
    davies = davies_bouldin_score(X, labels)
    ari = adjusted_rand_score(y, labels)
    nmi = normalized_mutual_info_score(y, labels)
    purity = calculate_purity(y, labels)
    
    print(f"Silhouette:      {silhouette:.4f}")
    print(f"Davies-Bouldin:  {davies:.4f}")
    print(f"ARI:             {ari:.4f}")
    print(f"NMI:             {nmi:.4f}")
    print(f"Purity:          {purity:.4f}")
    
    results = {
        'model': kmeans, 'labels': labels,
        'silhouette': silhouette, 'davies_bouldin': davies,
        'ari': ari, 'nmi': nmi, 'purity': purity
    }
    
    with open('results/models/kmeans_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("\n✓ Saved: results/models/kmeans_results.pkl")
    
    print("\n" + "="*70)
    print("K-MEANS COMPLETED!")
    print("="*70 + "\n")
    
    return results

if __name__ == "__main__":
    with open('results/models/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    X, y = data['X'], data['y']
    find_optimal_k(X)
    run_kmeans(X, y)
