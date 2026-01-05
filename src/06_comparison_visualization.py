#!/usr/bin/env python3
"""
06_comparison_visualization.py
==============================
So sánh kết quả của 3 thuật toán phân cụm

Tasks:
1. Tạo bảng so sánh các metrics
2. Visualize so sánh  
3. t-SNE visualization
4. Confusion matrices

Output:
- results/tables/comparison_table.csv
- results/figures/metrics_comparison.png
- results/figures/clustering_tsne_comparison.png
- results/figures/confusion_matrices.png
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
import pickle
import pandas as pd
from pathlib import Path

# Tạo thư mục
Path("results/tables").mkdir(parents=True, exist_ok=True)
Path("results/figures").mkdir(parents=True, exist_ok=True)

def load_all_results():
    """Load kết quả từ cả 3 thuật toán"""
    
    print("="*70)
    print("LOADING ALL RESULTS")
    print("="*70)
    
    with open('results/models/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    print("✓ Loaded preprocessed data")
    
    with open('results/models/kmeans_results.pkl', 'rb') as f:
        kmeans_results = pickle.load(f)
    print("✓ Loaded K-Means results")
    
    with open('results/models/hierarchical_results.pkl', 'rb') as f:
        hierarchical_results = pickle.load(f)
    print("✓ Loaded Hierarchical results")
    
    with open('results/models/gmm_results.pkl', 'rb') as f:
        gmm_results = pickle.load(f)
    print("✓ Loaded GMM results")
    
    return data, kmeans_results, hierarchical_results, gmm_results

def create_comparison_table(kmeans, hierarchical, gmm, save_path='results/tables/comparison_table.csv'):
    """Tạo bảng so sánh các metrics"""
    
    print("\n" + "="*70)
    print("CREATING COMPARISON TABLE")
    print("="*70)
    
    comparison = {
        'Algorithm': ['K-Means', 'Hierarchical', 'GMM'],
        'Silhouette': [kmeans['silhouette'], hierarchical['silhouette'], gmm['silhouette']],
        'Davies-Bouldin': [kmeans['davies_bouldin'], hierarchical['davies_bouldin'], gmm['davies_bouldin']],
        'ARI': [kmeans['ari'], hierarchical['ari'], gmm['ari']],
        'NMI': [kmeans['nmi'], hierarchical['nmi'], gmm['nmi']],
        'Purity': [kmeans['purity'], hierarchical['purity'], gmm['purity']]
    }
    
    df = pd.DataFrame(comparison)
    
    print("\n" + "="*80)
    print("COMPARISON TABLE - ALL ALGORITHMS")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)
    
    df.to_csv(save_path, index=False)
    print(f"\n✓ Saved comparison table to: {save_path}")
    
    return df

def plot_metrics_comparison(df, save_path='results/figures/metrics_comparison.png'):
    """Vẽ biểu đồ so sánh các metrics"""
    
    print("\n" + "="*70)
    print("PLOTTING METRICS COMPARISON")
    print("="*70)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Clustering Algorithms Comparison', fontsize=16, fontweight='bold')
    
    metrics = ['Silhouette', 'Davies-Bouldin', 'ARI', 'NMI', 'Purity']
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    
    for idx, metric in enumerate(metrics):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        
        values = df[metric].values
        bars = ax.bar(df['Algorithm'], values, color=colors, alpha=0.7, edgecolor='black')
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(f'{metric} Score', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        if metric == 'Davies-Bouldin':
            best_idx = values.argmin()
        else:
            best_idx = values.argmax()
        bars[best_idx].set_color('#f39c12')
        bars[best_idx].set_edgecolor('red')
        bars[best_idx].set_linewidth(3)
    
    fig.delaxes(axes[1, 2])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved metrics comparison to: {save_path}")
    plt.close()

def visualize_clustering_tsne(X, y, kmeans_labels, hier_labels, gmm_labels,
                              save_path='results/figures/clustering_tsne_comparison.png'):
    """Visualize kết quả phân cụm với t-SNE"""
    
    print("\n" + "="*70)
    print("GENERATING t-SNE VISUALIZATION")
    print("="*70)
    print("\nApplying t-SNE (this may take a few minutes)...")
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X)
    
    print("✓ t-SNE transformation completed")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle('Clustering Results (t-SNE 2D)', fontsize=16, fontweight='bold')
    
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    scatter1 = axes[0, 0].scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='tab10', alpha=0.6, s=5)
    axes[0, 0].set_title('Ground Truth', fontsize=14, fontweight='bold')
    plt.colorbar(scatter1, ax=axes[0, 0])
    
    scatter2 = axes[0, 1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=kmeans_labels, cmap='tab10', alpha=0.6, s=5)
    axes[0, 1].set_title('K-Means', fontsize=14, fontweight='bold')
    plt.colorbar(scatter2, ax=axes[0, 1])
    
    scatter3 = axes[1, 0].scatter(X_tsne[:, 0], X_tsne[:, 1], c=hier_labels, cmap='tab10', alpha=0.6, s=5)
    axes[1, 0].set_title('Hierarchical', fontsize=14, fontweight='bold')
    plt.colorbar(scatter3, ax=axes[1, 0])
    
    scatter4 = axes[1, 1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=gmm_labels, cmap='tab10', alpha=0.6, s=5)
    axes[1, 1].set_title('GMM', fontsize=14, fontweight='bold')
    plt.colorbar(scatter4, ax=axes[1, 1])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved t-SNE visualization to: {save_path}")
    plt.close()

def plot_confusion_matrices(y_true, kmeans_labels, hier_labels, gmm_labels,
                           save_path='results/figures/confusion_matrices.png'):
    """Vẽ confusion matrix cho cả 3 thuật toán"""
    
    print("\n" + "="*70)
    print("GENERATING CONFUSION MATRICES")
    print("="*70)
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('Confusion Matrices', fontsize=16, fontweight='bold')
    
    algorithms = [
        ('K-Means', kmeans_labels),
        ('Hierarchical', hier_labels),
        ('GMM', gmm_labels)
    ]
    
    for idx, (name, labels) in enumerate(algorithms):
        cm = confusion_matrix(y_true, labels)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=True)
        axes[idx].set_title(f'{name}', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Predicted Cluster')
        axes[idx].set_ylabel('True Label')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved confusion matrices to: {save_path}")
    plt.close()

def main():
    """Main function"""
    
    print("\n" + "🚀"*35)
    print("STEP 6: COMPARISON & VISUALIZATION")
    print("🚀"*35 + "\n")
    
    data, kmeans, hierarchical, gmm = load_all_results()
    
    X = data['X']
    y = data['y']
    
    df = create_comparison_table(kmeans, hierarchical, gmm)
    plot_metrics_comparison(df)
    visualize_clustering_tsne(X, y, kmeans['labels'], hierarchical['labels'], gmm['labels'])
    plot_confusion_matrices(y, kmeans['labels'], hierarchical['labels'], gmm['labels'])
    
    print("\n" + "="*70)
    print("✓ ALL COMPARISONS COMPLETED!")
    print("="*70)
    print("\nGenerated files:")
    print("  - results/tables/comparison_table.csv")
    print("  - results/figures/metrics_comparison.png")
    print("  - results/figures/clustering_tsne_comparison.png")
    print("  - results/figures/confusion_matrices.png")
    print("\n")

if __name__ == "__main__":
    main()
