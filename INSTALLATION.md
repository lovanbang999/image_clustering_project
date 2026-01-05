# Hướng dẫn Cài đặt và Chạy

## 🚀 Cài đặt nhanh

### Bước 1: Tạo virtual environment

```bash
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc
venv\Scripts\activate  # Windows
```

### Bước 2: Cài đặt dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Lưu ý:** Quá trình cài TensorFlow có thể mất 5-10 phút.

### Bước 3: Chạy project

#### Option A: Chạy tự động toàn bộ

```bash
python run_all.py
```

#### Option B: Chạy từng bước

```bash
python src/01_data_exploration.py
python src/02_preprocessing.py
python src/03_kmeans_clustering.py
python src/04_hierarchical_clustering.py
python src/05_gmm_clustering.py
python src/06_comparison_visualization.py
```

## 📊 Kết quả

Sau khi chạy xong, kết quả sẽ ở trong thư mục `results/`:

```
results/
├── figures/
│   ├── cifar10_samples.png
│   ├── pca_variance.png
│   ├── kmeans_optimal_k.png
│   ├── dendrogram.png
│   ├── gmm_optimal_components.png
│   ├── clustering_visualization.png
│   └── metrics_comparison.png
├── models/
│   ├── preprocessed_data.pkl
│   ├── kmeans_results.pkl
│   ├── hierarchical_results.pkl
│   └── gmm_results.pkl
└── tables/
    └── comparison_table.csv
```

## ⚠️ Xử lý lỗi thường gặp

### Lỗi: "No module named 'tensorflow'"

```bash
pip install tensorflow==2.13.0
```

### Lỗi: "Could not load dynamic library 'libcudart.so'"

Đây là warning của TensorFlow, có thể bỏ qua. Hoặc cài CPU version:

```bash
pip install tensorflow-cpu==2.13.0
```

### Lỗi thiếu matplotlib backend

```bash
pip install matplotlib pillow
```

## 💻 Yêu cầu hệ thống

- Python 3.8 trở lên
- RAM: 4GB (khuyến nghị 8GB)
- Dung lượng ổ cứng: ~2GB
- Thời gian chạy: 10-15 phút
