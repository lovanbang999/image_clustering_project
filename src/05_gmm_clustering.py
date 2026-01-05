#!/usr/bin/env python3
"""05_gmm_clustering.py - Gaussian Mixture Model"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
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

def find_optimal_components(X, n_range=range(5, 15)):
    """Tìm số components tối ưu"""
    print("\n" + "="*70)
    print("FINDING OPTIMAL COMPONENTS")
    print("="*70)
    
    bics = []
    aics = []
    
    for n in n_range:
        gmm = GaussianMixture(n_components=n, random_state=42, n_init=10)
        gmm.fit(X)
        bics.append(gmm.bic(X))
        aics.append(gmm.aic(X))
        print(f"n={n}: BIC={bics[-1]:.2f}, AIC={aics[-1]:.2f}")
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(n_range, bics, 'bo-')
    axes[0].set_xlabel('Components')
    axes[0].set_ylabel('BIC')
    axes[0].set_title('BIC Score (lower is better)')
    axes[0].grid(True)
    
    axes[1].plot(n_range, aics, 'ro-')
    axes[1].set_xlabel('Components')
    axes[1].set_ylabel('AIC')
    axes[1].set_title('AIC Score (lower is better)')
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('results/figures/gmm_optimal_components.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: results/figures/gmm_optimal_components.png")
    plt.close()

def run_gmm(X, y, n_components=10):
    """Chạy GMM"""
    print("\n" + "="*70)
    print("GAUSSIAN MIXTURE MODEL")
    print("="*70)
    
    print(f"\nFitting GMM (n_components={n_components})...")
    gmm = GaussianMixture(n_components=n_components, random_state=42, n_init=10)
    gmm.fit(X)
    labels = gmm.predict(X)
    probs = gmm.predict_proba(X)
    
    print("\nMetrics:")
    print("-"*40)
    silhouette = silhouette_score(X, labels)
    davies = davies_bouldin_score(X, labels)
    ari = adjusted_rand_score(y, labels)
    nmi = normalized_mutual_info_score(y, labels)
    purity = calculate_purity(y, labels)
    bic = gmm.bic(X)
    aic = gmm.aic(X)
    
    print(f"Silhouette:      {silhouette:.4f}")
    print(f"Davies-Bouldin:  {davies:.4f}")
    print(f"ARI:             {ari:.4f}")
    print(f"NMI:             {nmi:.4f}")
    print(f"Purity:          {purity:.4f}")
    print(f"BIC:             {bic:.2f}")
    print(f"AIC:             {aic:.2f}")
    
    results = {
        'model': gmm, 'labels': labels, 'probabilities': probs,
        'silhouette': silhouette, 'davies_bouldin': davies,
        'ari': ari, 'nmi': nmi, 'purity': purity,
        'bic': bic, 'aic': aic
    }
    
    with open('results/models/gmm_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("\n✓ Saved: results/models/gmm_results.pkl")
    
    print("\n" + "="*70)
    print("GMM COMPLETED!")
    print("="*70 + "\n")
    
    return results

if __name__ == "__main__":
    with open('results/models/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    X, y = data['X'], data['y']
    find_optimal_components(X)
    run_gmm(X, y)
