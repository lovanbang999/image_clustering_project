#!/bin/bash

# Script tạo tất cả files còn lại

cat > src/02_preprocessing.py << 'PYTHON_EOF'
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
PYTHON_EOF

cat > src/03_kmeans_clustering.py << 'PYTHON_EOF'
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
PYTHON_EOF

cat > src/04_hierarchical_clustering.py << 'PYTHON_EOF'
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
        data = pickle.dump(f)
    
    X, y = data['X'], data['y']
    plot_dendrogram(X)
    run_hierarchical(X, y)
PYTHON_EOF

cat > src/05_gmm_clustering.py << 'PYTHON_EOF'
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
PYTHON_EOF

cat > src/06_comparison_visualization.py << 'PYTHON_EOF'
#!/usr/bin/env python3
"""06_comparison_visualization.py - So sánh và visualization"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import pandas as pd
import pickle

def load_results():
    """Load tất cả kết quả"""
    with open('results/models/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    with open('results/models/kmeans_results.pkl', 'rb') as f:
        kmeans = pickle.load(f)
    with open('results/models/hierarchical_results.pkl', 'rb') as f:
        hierarchical = pickle.load(f)
    with open('results/models/gmm_results.pkl', 'rb') as f:
        gmm = pickle.load(f)
    return data, kmeans, hierarchical, gmm

def create_comparison_table(kmeans, hierarchical, gmm):
    """Tạo bảng so sánh"""
    print("\n" + "="*70)
    print("COMPARISON TABLE")
    print("="*70)
    
    df = pd.DataFrame({
        'Algorithm': ['K-Means', 'Hierarchical', 'GMM'],
        'Silhouette': [kmeans['silhouette'], hierarchical['silhouette'], gmm['silhouette']],
        'Davies-Bouldin': [kmeans['davies_bouldin'], hierarchical['davies_bouldin'], gmm['davies_bouldin']],
        'ARI': [kmeans['ari'], hierarchical['ari'], gmm['ari']],
        'NMI': [kmeans['nmi'], hierarchical['nmi'], gmm['nmi']],
        'Purity': [kmeans['purity'], hierarchical['purity'], gmm['purity']]
    })
    
    print(df.to_string(index=False))
    df.to_csv('results/tables/comparison_table.csv', index=False)
    print("\n✓ Saved: results/tables/comparison_table.csv")
    
    return df

def plot_metrics_comparison(df):
    """Vẽ biểu đồ so sánh"""
    print("\nGenerating metrics comparison plot...")
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Algorithms Comparison', fontsize=16, fontweight='bold')
    
    metrics = ['Silhouette', 'Davies-Bouldin', 'ARI', 'NMI', 'Purity']
    
    for idx, metric in enumerate(metrics):
        row, col = idx // 3, idx % 3
        ax = axes[row, col]
        
        values = df[metric].values
        bars = ax.bar(df['Algorithm'], values, color=['skyblue', 'lightcoral', 'lightgreen'])
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height,
                   f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_title(metric, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
    
    fig.delaxes(axes[1, 2])
    plt.tight_layout()
    plt.savefig('results/figures/metrics_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/figures/metrics_comparison.png")
    plt.close()

def visualize_tsne(X, y, kmeans_labels, hier_labels, gmm_labels):
    """Visualize với t-SNE"""
    print("\nGenerating t-SNE visualization...")
    
    tsne = TSNE(n_components=2, random_state=42)
    X_tsne = tsne.fit_transform(X)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('Clustering Results (t-SNE)', fontsize=16, fontweight='bold')
    
    # Ground truth
    axes[0,0].scatter(X_tsne[:,0], X_tsne[:,1], c=y, cmap='tab10', alpha=0.6, s=5)
    axes[0,0].set_title('Ground Truth')
    
    # K-Means
    axes[0,1].scatter(X_tsne[:,0], X_tsne[:,1], c=kmeans_labels, cmap='tab10', alpha=0.6, s=5)
    axes[0,1].set_title('K-Means')
    
    # Hierarchical
    axes[1,0].scatter(X_tsne[:,0], X_tsne[:,1], c=hier_labels, cmap='tab10', alpha=0.6, s=5)
    axes[1,0].set_title('Hierarchical')
    
    # GMM
    axes[1,1].scatter(X_tsne[:,0], X_tsne[:,1], c=gmm_labels, cmap='tab10', alpha=0.6, s=5)
    axes[1,1].set_title('GMM')
    
    plt.tight_layout()
    plt.savefig('results/figures/clustering_visualization.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/figures/clustering_visualization.png")
    plt.close()

def main():
    print("="*70)
    print("COMPARISON & VISUALIZATION")
    print("="*70)
    
    data, kmeans, hierarchical, gmm = load_results()
    X, y = data['X'], data['y']
    
    df = create_comparison_table(kmeans, hierarchical, gmm)
    plot_metrics_comparison(df)
    visualize_tsne(X, y, kmeans['labels'], hierarchical['labels'], gmm['labels'])
    
    print("\n" + "="*70)
    print("ALL COMPLETED!")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
PYTHON_EOF

chmod +x src/*.py

