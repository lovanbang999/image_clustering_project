#!/usr/bin/env python3
"""04_hierarchical_clustering.py - Hierarchical Clustering"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.cluster.hierarchy import dendrogram, linkage
import pickle

def calculate_purity(y_true, y_pred):
    """Tính Purity"""
    matrix = np.zeros((len(np.unique(y_true)), len(np.unique(y_pred))))
    for i, true_label in enumerate(np.unique(y_true)):
        for j, pred_label in enumerate(np.unique(y_pred)):
            matrix[i, j] = np.sum((y_true == true_label) & (y_pred == pred_label))
    return np.sum(np.max(matrix, axis=0)) / np.sum(matrix)

def plot_dendrogram(X):
    """Vẽ dendrogram"""
    print("\nGenerating dendrogram...")
    
    n_samples = min(500, X.shape[0])
    X_sample = X[:n_samples]
    Z = linkage(X_sample, method='ward')
    
    plt.figure(figsize=(15, 6))
    dendrogram(Z, truncate_mode='lastp', p=30)
    plt.title('Hierarchical Clustering Dendrogram', fontsize=14)
    plt.xlabel('Sample Index')
    plt.ylabel('Distance')
    plt.tight_layout()
    plt.savefig('results/figures/dendrogram.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/figures/dendrogram.png")
    plt.close()

def run_hierarchical(X, y, n_clusters=10):
    """Chạy Hierarchical Clustering"""
    print("\n" + "="*70)
    print("HIERARCHICAL CLUSTERING")
    print("="*70)
    
    print(f"\nFitting Agglomerative (n_clusters={n_clusters})...")
    hierarchical = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    labels = hierarchical.fit_predict(X)
    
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
        'model': hierarchical, 'labels': labels,
        'silhouette': silhouette, 'davies_bouldin': davies,
        'ari': ari, 'nmi': nmi, 'purity': purity
    }
    
    with open('results/models/hierarchical_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("\n✓ Saved: results/models/hierarchical_results.pkl")
    
    print("\n" + "="*70)
    print("HIERARCHICAL COMPLETED!")
    print("="*70 + "\n")
    
    return results

if __name__ == "__main__":
    with open('results/models/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    X, y = data['X'], data['y']
    plot_dendrogram(X)
    run_hierarchical(X, y)
