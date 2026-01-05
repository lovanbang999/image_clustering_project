#!/bin/bash

# clean.sh - Dọn dẹp kết quả để chạy lại từ đầu

echo "=================================="
echo "  CLEANING UP RESULTS"
echo "=================================="
echo ""
echo "This will delete all results in:"
echo "  - results/figures/"
echo "  - results/models/"
echo "  - results/tables/"
echo ""
read -p "Are you sure? (y/N): " confirm

if [ "$confirm" = "y" ] || [ "$confirm" = "Y" ]; then
    echo ""
    echo "Cleaning..."
    rm -rf results/figures/*
    rm -rf results/models/*
    rm -rf results/tables/*
    echo "✓ Cleaned!"
    echo ""
    echo "You can now run the pipeline again:"
    echo "  python run_all.py"
else
    echo "Cancelled."
fi
