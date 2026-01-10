#!/usr/bin/env python3
"""
app.py - Web Demo cho Image Clustering Project
Chạy bằng: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.datasets import cifar10
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.manifold import TSNE
from sklearn.metrics import (
    silhouette_score, 
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
import pickle
from pathlib import Path
import time

# Page config
st.set_page_config(
    page_title="Image Clustering Demo",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #2E86DE;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2C3E50;
        margin-top: 2rem;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #2E86DE;
    }
    </style>
""", unsafe_allow_html=True)

# Class names
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

# Helper functions
@st.cache_data
def load_cifar10_data(n_samples=10000):
    """Load CIFAR-10 dataset"""
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()
    X = X_test[:n_samples]
    y = y_test[:n_samples].flatten()
    return X, y

def calculate_purity(y_true, y_pred):
    """Calculate clustering purity"""
    matrix = np.zeros((len(np.unique(y_true)), len(np.unique(y_pred))))
    for i, true_label in enumerate(np.unique(y_true)):
        for j, pred_label in enumerate(np.unique(y_pred)):
            matrix[i, j] = np.sum((y_true == true_label) & (y_pred == pred_label))
    return np.sum(np.max(matrix, axis=0)) / np.sum(matrix)

@st.cache_data
def preprocess_data(X, n_components=50):
    """Preprocess images"""
    X_norm = X.astype('float32') / 255.0
    X_flat = X_norm.reshape(len(X), -1)
    
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_flat)
    
    scaler = StandardScaler()
    X_final = scaler.fit_transform(X_pca)
    
    return X_final, pca, scaler

def run_clustering(X, y, algorithm, n_clusters):
    """Run clustering algorithm"""
    if algorithm == "K-Means":
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    elif algorithm == "Hierarchical":
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    else:  # GMM
        model = GaussianMixture(n_components=n_clusters, random_state=42, n_init=10)
    
    labels = model.fit_predict(X)
    
    # Calculate metrics
    metrics = {
        'Silhouette': silhouette_score(X, labels),
        'Davies-Bouldin': davies_bouldin_score(X, labels),
        'ARI': adjusted_rand_score(y, labels),
        'NMI': normalized_mutual_info_score(y, labels),
        'Purity': calculate_purity(y, labels)
    }
    
    return labels, metrics, model

@st.cache_data
def compute_tsne(X):
    """Compute t-SNE for visualization"""
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    return tsne.fit_transform(X)

# Main app
def main():
    # Header
    st.markdown('<p class="main-header">🖼️ Image Clustering Demo</p>', unsafe_allow_html=True)
    st.markdown("### Phân cụm ảnh CIFAR-10 với K-Means, Hierarchical và GMM")
    
    # Sidebar
    st.sidebar.title("⚙️ Cài đặt")
    
    # Dataset settings
    st.sidebar.subheader("📊 Dataset")
    n_samples = st.sidebar.slider(
        "Số lượng ảnh",
        min_value=1000,
        max_value=10000,
        value=5000,
        step=500,
        help="Chọn số lượng ảnh để phân cụm (nhiều hơn = chậm hơn)"
    )
    
    n_components = st.sidebar.slider(
        "Số components PCA",
        min_value=20,
        max_value=100,
        value=50,
        step=10,
        help="Số chiều sau khi giảm chiều bằng PCA"
    )
    
    # Algorithm settings
    st.sidebar.subheader("🤖 Thuật toán")
    algorithm = st.sidebar.selectbox(
        "Chọn thuật toán",
        ["K-Means", "Hierarchical", "GMM"]
    )
    
    n_clusters = st.sidebar.slider(
        "Số clusters",
        min_value=5,
        max_value=15,
        value=10,
        step=1,
        help="Số cụm để phân loại"
    )
    
    # Run button
    run_button = st.sidebar.button("🚀 Chạy phân cụm", type="primary", use_container_width=True)
    
    # Compare button
    compare_all = st.sidebar.button("📊 So sánh tất cả", use_container_width=True)
    
    # Main content
    if run_button:
        with st.spinner('Đang tải và xử lý dữ liệu...'):
            # Load data
            X_images, y = load_cifar10_data(n_samples)
            st.success(f"✅ Đã tải {n_samples} ảnh từ CIFAR-10")
            
            # Show sample images
            st.markdown('<p class="sub-header">📸 Mẫu ảnh từ dataset</p>', unsafe_allow_html=True)
            cols = st.columns(10)
            indices = np.random.choice(len(X_images), 10, replace=False)
            for i, idx in enumerate(indices):
                with cols[i]:
                    st.image(X_images[idx], caption=CLASS_NAMES[y[idx]], use_container_width=True)
            
            # Preprocessing
            with st.spinner('Đang tiền xử lý và trích xuất đặc trưng...'):
                X_processed, pca, scaler = preprocess_data(X_images, n_components)
            
            st.success(f"✅ Đã giảm chiều xuống {n_components} components (Variance: {pca.explained_variance_ratio_.sum():.2%})")
            
            # Show PCA variance
            st.markdown('<p class="sub-header">📉 Phân tích PCA</p>', unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            
            with col1:
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.bar(range(1, n_components+1), pca.explained_variance_ratio_)
                ax.set_xlabel('Component')
                ax.set_ylabel('Variance Ratio')
                ax.set_title('Individual Variance per Component')
                st.pyplot(fig)
                plt.close()
            
            with col2:
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.plot(range(1, n_components+1), np.cumsum(pca.explained_variance_ratio_))
                ax.axhline(0.9, color='r', linestyle='--', label='90%')
                ax.set_xlabel('Components')
                ax.set_ylabel('Cumulative Variance')
                ax.set_title('Cumulative Variance Explained')
                ax.legend()
                st.pyplot(fig)
                plt.close()
            
            # Run clustering
            st.markdown(f'<p class="sub-header">🎯 Kết quả phân cụm - {algorithm}</p>', unsafe_allow_html=True)
            
            with st.spinner(f'Đang chạy {algorithm}...'):
                start_time = time.time()
                labels, metrics, model = run_clustering(X_processed, y, algorithm, n_clusters)
                elapsed = time.time() - start_time
            
            st.success(f"✅ Hoàn thành trong {elapsed:.2f}s")
            
            # Show metrics
            st.markdown("#### 📊 Các chỉ số đánh giá")
            cols = st.columns(5)
            metric_colors = ['#2E86DE', '#EE5A6F', '#10AC84', '#F79F1F', '#5F27CD']
            
            for i, (metric_name, value) in enumerate(metrics.items()):
                with cols[i]:
                    delta = None
                    if metric_name == "Davies-Bouldin":
                        delta_color = "inverse"
                    else:
                        delta_color = "normal"
                    
                    st.metric(
                        label=metric_name,
                        value=f"{value:.4f}",
                        help=f"Giá trị {metric_name} score"
                    )
            
            # Class distribution
            st.markdown("#### 📈 Phân bố các cluster")
            col1, col2 = st.columns([1, 2])
            
            with col1:
                cluster_counts = pd.Series(labels).value_counts().sort_index()
                st.dataframe(
                    pd.DataFrame({
                        'Cluster': cluster_counts.index,
                        'Số ảnh': cluster_counts.values
                    }),
                    hide_index=True,
                    use_container_width=True
                )
            
            with col2:
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.bar(cluster_counts.index, cluster_counts.values, color='#2E86DE', alpha=0.7)
                ax.set_xlabel('Cluster ID')
                ax.set_ylabel('Number of Images')
                ax.set_title(f'{algorithm} - Cluster Distribution')
                ax.grid(axis='y', alpha=0.3)
                st.pyplot(fig)
                plt.close()
            
            # t-SNE visualization
            st.markdown("#### 🗺️ Trực quan hóa t-SNE")
            with st.spinner('Đang tính toán t-SNE (có thể mất vài phút)...'):
                X_tsne = compute_tsne(X_processed)
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig, ax = plt.subplots(figsize=(8, 6))
                scatter = ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, 
                                    cmap='tab10', alpha=0.6, s=10)
                ax.set_title('Ground Truth Labels', fontsize=14, fontweight='bold')
                plt.colorbar(scatter, ax=ax)
                st.pyplot(fig)
                plt.close()
            
            with col2:
                fig, ax = plt.subplots(figsize=(8, 6))
                scatter = ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c=labels, 
                                    cmap='tab10', alpha=0.6, s=10)
                ax.set_title(f'{algorithm} Clusters', fontsize=14, fontweight='bold')
                plt.colorbar(scatter, ax=ax)
                st.pyplot(fig)
                plt.close()
            
            # Sample images from clusters
            st.markdown("#### 🖼️ Ảnh mẫu từ các cluster")
            selected_cluster = st.selectbox(
                "Chọn cluster để xem ảnh mẫu:",
                range(n_clusters)
            )
            
            cluster_indices = np.where(labels == selected_cluster)[0]
            sample_indices = np.random.choice(cluster_indices, min(10, len(cluster_indices)), replace=False)
            
            cols = st.columns(10)
            for i, idx in enumerate(sample_indices):
                with cols[i]:
                    st.image(X_images[idx], 
                            caption=f"True: {CLASS_NAMES[y[idx]]}", 
                            use_container_width=True)
    
    elif compare_all:
        with st.spinner('Đang chạy so sánh tất cả thuật toán...'):
            # Load data
            X_images, y = load_cifar10_data(n_samples)
            X_processed, pca, scaler = preprocess_data(X_images, n_components)
            
            st.markdown('<p class="sub-header">📊 So sánh các thuật toán</p>', unsafe_allow_html=True)
            
            # Run all algorithms
            results = {}
            progress_bar = st.progress(0)
            
            algorithms = ["K-Means", "Hierarchical", "GMM"]
            for i, algo in enumerate(algorithms):
                with st.spinner(f'Đang chạy {algo}...'):
                    labels, metrics, model = run_clustering(X_processed, y, algo, n_clusters)
                    results[algo] = {'labels': labels, 'metrics': metrics}
                progress_bar.progress((i + 1) / len(algorithms))
            
            # Create comparison table
            comparison_data = []
            for algo, result in results.items():
                row = {'Algorithm': algo}
                row.update(result['metrics'])
                comparison_data.append(row)
            
            df_comparison = pd.DataFrame(comparison_data)
            
            # Display table
            st.markdown("#### 📋 Bảng so sánh")
            st.dataframe(
                df_comparison.set_index('Algorithm').style.highlight_max(
                    subset=['Silhouette', 'ARI', 'NMI', 'Purity'],
                    color='lightgreen'
                ).highlight_min(
                    subset=['Davies-Bouldin'],
                    color='lightgreen'
                ),
                use_container_width=True
            )
            
            # Plot comparison
            st.markdown("#### 📊 Biểu đồ so sánh")
            metrics_to_plot = ['Silhouette', 'Davies-Bouldin', 'ARI', 'NMI', 'Purity']
            
            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            fig.suptitle('Algorithm Comparison', fontsize=16, fontweight='bold')
            
            colors = ['#3498db', '#e74c3c', '#2ecc71']
            
            for idx, metric in enumerate(metrics_to_plot):
                row = idx // 3
                col = idx % 3
                ax = axes[row, col]
                
                values = df_comparison[metric].values
                bars = ax.bar(df_comparison['Algorithm'], values, color=colors, alpha=0.7)
                
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
                
                ax.set_ylabel(metric)
                ax.set_title(metric)
                ax.grid(axis='y', alpha=0.3)
            
            fig.delaxes(axes[1, 2])
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # t-SNE comparison
            st.markdown("#### 🗺️ So sánh t-SNE")
            with st.spinner('Đang tính toán t-SNE...'):
                X_tsne = compute_tsne(X_processed)
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 14))
            fig.suptitle('Clustering Results Comparison (t-SNE)', fontsize=16, fontweight='bold')
            
            # Ground truth
            scatter = axes[0, 0].scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, 
                                        cmap='tab10', alpha=0.6, s=5)
            axes[0, 0].set_title('Ground Truth', fontsize=14, fontweight='bold')
            plt.colorbar(scatter, ax=axes[0, 0])
            
            # Each algorithm
            for idx, (algo, result) in enumerate(results.items()):
                row = (idx + 1) // 2
                col = (idx + 1) % 2
                scatter = axes[row, col].scatter(X_tsne[:, 0], X_tsne[:, 1], 
                                                c=result['labels'], cmap='tab10', alpha=0.6, s=5)
                axes[row, col].set_title(algo, fontsize=14, fontweight='bold')
                plt.colorbar(scatter, ax=axes[row, col])
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
    
    else:
        # Welcome message
        st.info("""
        👋 **Chào mừng đến với Image Clustering Demo!**
        
        ### Hướng dẫn sử dụng:
        1. Chọn số lượng ảnh và số components PCA ở thanh bên
        2. Chọn thuật toán phân cụm (K-Means, Hierarchical, hoặc GMM)
        3. Chọn số clusters
        4. Nhấn **"🚀 Chạy phân cụm"** để xem kết quả
        5. Hoặc nhấn **"📊 So sánh tất cả"** để so sánh 3 thuật toán
        
        ### Các thuật toán:
        - **K-Means**: Phân cụm dựa trên khoảng cách đến centroid
        - **Hierarchical**: Phân cụm theo cây phân cấp
        - **GMM**: Mô hình hỗn hợp Gaussian (probabilistic)
        
        ### Metrics:
        - **Silhouette**: Đo độ phân tách giữa các cluster (càng cao càng tốt)
        - **Davies-Bouldin**: Tỷ lệ khoảng cách trong/ngoài cluster (càng thấp càng tốt)
        - **ARI**: Adjusted Rand Index - so với ground truth
        - **NMI**: Normalized Mutual Information - so với ground truth
        - **Purity**: Độ tinh khiết của cluster
        """)
        
        # Show dataset info
        st.markdown("### 📊 Thông tin Dataset CIFAR-10")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Số classes", "10")
        with col2:
            st.metric("Kích thước ảnh", "32×32×3")
        with col3:
            st.metric("Tổng ảnh test", "10,000")
        
        # Show class names
        st.markdown("#### 🏷️ Các class trong CIFAR-10:")
        cols = st.columns(5)
        for i, name in enumerate(CLASS_NAMES):
            with cols[i % 5]:
                st.write(f"**{i}**: {name}")

if __name__ == "__main__":
    main()
    