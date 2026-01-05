#!/usr/bin/env python3
"""
test_installation.py

Script kiểm tra xem tất cả thư viện đã được cài đặt đúng chưa
"""

import sys

def test_import(module_name, package_name=None):
    """Test import một module"""
    try:
        __import__(module_name)
        print(f"✓ {package_name or module_name}")
        return True
    except ImportError as e:
        print(f"✗ {package_name or module_name}: {e}")
        return False

def main():
    """Main function"""
    print("="*70)
    print("TESTING INSTALLATION")
    print("="*70)
    
    print("\nChecking Python version...")
    version = sys.version_info
    print(f"Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ required!")
        return False
    
    print("\nChecking required packages...")
    print("-"*70)
    
    packages = [
        ('numpy', 'numpy'),
        ('pandas', 'pandas'),
        ('matplotlib', 'matplotlib'),
        ('seaborn', 'seaborn'),
        ('sklearn', 'scikit-learn'),
        ('scipy', 'scipy'),
        ('tensorflow', 'tensorflow'),
        ('PIL', 'pillow'),
        ('tqdm', 'tqdm'),
    ]
    
    all_ok = True
    for module, package in packages:
        if not test_import(module, package):
            all_ok = False
    
    print("-"*70)
    
    if all_ok:
        print("\n✅ All packages installed correctly!")
        print("\nYou can now run the project:")
        print("  python run_all.py")
        return True
    else:
        print("\n❌ Some packages are missing!")
        print("\nPlease run:")
        print("  pip install -r requirements.txt")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
