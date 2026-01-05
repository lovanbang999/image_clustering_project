# Image Clustering Project - CIFAR-10

Đồ án **Phân cụm ảnh theo nội dung tương tự** sử dụng dataset CIFAR-10 và 3 thuật toán clustering: K-Means, Hierarchical Clustering, và Gaussian Mixture Model (GMM).

## 📋 Mô tả dự án

Dự án thực hiện phân cụm ảnh không giám sát (unsupervised image clustering) nhằm tự động nhóm các ảnh có nội dung tương tự vào cùng một cụm mà không cần nhãn huấn luyện trước.

### Mục tiêu:
- Phân cụm 10 loại đối tượng từ CIFAR-10
- So sánh hiệu năng của 3 thuật toán clustering
- Đánh giá kết quả bằng nhiều metrics khác nhau

### Dataset:
- **CIFAR-10**: 60,000 ảnh màu 32×32 pixels
- 10 lớp: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- Mỗi lớp: 6,000 ảnh

## 🚀 Cài đặt

### 1. Clone/Download project

### 2. Tạo virtual environment (khuyến nghị)

```bash
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc
venv\Scripts\activate  # Windows
```

### 3. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

## 🎯 Sử dụng

### Option 1: Chạy tự động toàn bộ pipeline

```bash
python run_all.py
```

### Option 2: Chạy từng bước

```bash
python src/01_data_exploration.py
python src/02_preprocessing.py
python src/03_kmeans_clustering.py
python src/04_hierarchical_clustering.py
python src/05_gmm_clustering.py
python src/06_comparison_visualization.py
```

## ⏱️ Thời gian chạy: ~10-15 phút

## 📊 Kết quả được lưu trong thư mục `results/`
