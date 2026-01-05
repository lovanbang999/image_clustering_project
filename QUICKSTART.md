# ⚡ QUICKSTART - Bắt đầu nhanh

## 📥 Bước 1: Giải nén

```bash
tar -xzf image_clustering_project.tar.gz
cd image_clustering_project
```

## 🔧 Bước 2: Cài đặt

```bash
# Tạo virtual environment
python3 -m venv venv
source venv/bin/activate

# Cài packages
pip install -r requirements.txt

# Test cài đặt
python test_installation.py
```

## 🚀 Bước 3: Chạy

```bash
# Chạy toàn bộ pipeline
python run_all.py
```

**Thời gian:** ~10-15 phút

## 📊 Bước 4: Xem kết quả

Mở thư mục `results/` để xem:
- `figures/` - Tất cả hình ảnh visualization
- `tables/` - Bảng so sánh metrics (CSV)
- `models/` - Models và dữ liệu đã xử lý

## 🔄 Chạy lại

```bash
# Dọn dẹp kết quả cũ
./clean.sh

# Chạy lại
python run_all.py
```

## 📝 Chạy từng bước (optional)

```bash
python src/01_data_exploration.py      # Khảo sát data
python src/02_preprocessing.py         # Tiền xử lý
python src/03_kmeans_clustering.py     # K-Means
python src/04_hierarchical_clustering.py  # Hierarchical
python src/05_gmm_clustering.py        # GMM
python src/06_comparison_visualization.py  # So sánh
```

## ❓ Gặp vấn đề?

Xem file `INSTALLATION.md` để biết chi tiết.
