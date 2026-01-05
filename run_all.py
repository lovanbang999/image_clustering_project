#!/usr/bin/env python3
"""
run_all.py

Script tự động chạy toàn bộ pipeline phân cụm ảnh CIFAR-10
"""

import os
import sys
import time
from pathlib import Path

def print_header(text):
    """In header đẹp"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")

def run_script(script_name, description):
    """Chạy một script và đo thời gian"""
    print_header(f"STEP: {description}")
    
    start_time = time.time()
    
    # Chạy script
    exit_code = os.system(f"python src/{script_name}")
    
    elapsed = time.time() - start_time
    
    if exit_code != 0:
        print(f"\n❌ ERROR: {script_name} failed!")
        sys.exit(1)
    
    print(f"\n✓ Completed in {elapsed:.2f} seconds")
    return elapsed

def main():
    """Main function"""
    
    print_header("IMAGE CLUSTERING PROJECT - FULL PIPELINE")
    print("This script will run the entire clustering pipeline:")
    print("  1. Data exploration")
    print("  2. Preprocessing")
    print("  3. K-Means clustering")
    print("  4. Hierarchical clustering")
    print("  5. GMM clustering")
    print("  6. Comparison & visualization")
    print("\nEstimated time: 10-15 minutes\n")
    
    input("Press ENTER to continue or Ctrl+C to cancel...")
    
    # Tạo thư mục results nếu chưa có
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    Path("results/models").mkdir(parents=True, exist_ok=True)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    
    total_start = time.time()
    
    # Run all scripts
    scripts = [
        ("01_data_exploration.py", "Data Exploration & Visualization"),
        ("02_preprocessing.py", "Data Preprocessing & Feature Extraction"),
        ("03_kmeans_clustering.py", "K-Means Clustering"),
        ("04_hierarchical_clustering.py", "Hierarchical Clustering"),
        ("05_gmm_clustering.py", "Gaussian Mixture Model"),
        ("06_comparison_visualization.py", "Results Comparison & Visualization")
    ]
    
    times = []
    for script, description in scripts:
        elapsed = run_script(script, description)
        times.append(elapsed)
    
    # Summary
    total_time = time.time() - total_start
    
    print_header("PIPELINE COMPLETED!")
    print("Execution time breakdown:")
    print("-" * 70)
    for i, (script, desc) in enumerate(scripts):
        print(f"  {i+1}. {desc:45s} {times[i]:6.2f}s")
    print("-" * 70)
    print(f"  {'TOTAL':45s} {total_time:6.2f}s")
    
    print("\n📁 Results saved in: ./results/")
    print("   ├── figures/  - All visualizations")
    print("   ├── models/   - Trained models & preprocessed data")
    print("   └── tables/   - Comparison tables")
    
    print("\n🎉 All done! Check the results folder for outputs.\n")

if __name__ == "__main__":
    main()
