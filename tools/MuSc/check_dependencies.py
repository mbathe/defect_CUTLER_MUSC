#!/usr/bin/env python3
"""
Script de vérification des dépendances pour MuSc Custom Testing
"""

import sys
import importlib
import subprocess

def check_python_version():
    """Vérifier la version de Python"""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    if version.major < 3 or (version.major == 3 and version.minor < 7):
        print("❌ Python 3.7+ requis")
        return False
    else:
        print("✅ Version Python OK")
        return True

def check_module(module_name, package_name=None):
    """Vérifier qu'un module est installé"""
    try:
        importlib.import_module(module_name)
        print(f"✅ {module_name}")
        return True
    except ImportError:
        print(f"❌ {module_name} manquant")
        if package_name:
            print(f"   Installation: pip install {package_name}")
        return False

def check_pytorch():
    """Vérifier PyTorch et CUDA"""
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
        
        if torch.cuda.is_available():
            print(f"✅ CUDA disponible - {torch.cuda.device_count()} GPU(s)")
            print(f"   Device actuel: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠️  CUDA non disponible - utilisation CPU uniquement")
        return True
    except ImportError:
        print("❌ PyTorch manquant")
        print("   Installation: pip install torch torchvision")
        return False

def check_musc_modules():
    """Vérifier les modules spécifiques à MuSc"""
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    required_files = [
        'models/modules/_LNAMD.py',
        'models/modules/_MSM.py', 
        'models/modules/_RsCIN.py',
        'models/backbone/_backbones.py',
        'models/backbone/open_clip/__init__.py'
    ]
    
    all_good = True
    for file_path in required_files:
        full_path = os.path.join(current_dir, file_path)
        if os.path.exists(full_path):
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path} manquant")
            all_good = False
    
    return all_good

def main():
    print("=== Vérification des dépendances MuSc Custom Testing ===\n")
    
    all_checks = []
    
    # Vérifier Python
    all_checks.append(check_python_version())
    print()
    
    # Modules Python standard
    print("Modules Python requis:")
    modules = [
        ('numpy', 'numpy'),
        ('PIL', 'Pillow'),
        ('cv2', 'opencv-python'),
        ('torchvision', 'torchvision'),
        ('tqdm', 'tqdm')
    ]
    
    for module, package in modules:
        all_checks.append(check_module(module, package))
    print()
    
    # PyTorch et CUDA
    print("PyTorch et CUDA:")
    all_checks.append(check_pytorch())
    print()
    
    # Modules MuSc
    print("Modules MuSc:")
    all_checks.append(check_musc_modules())
    print()
    
    # Résumé
    if all(all_checks):
        print("🎉 Toutes les dépendances sont satisfaites !")
        print("\nVous pouvez maintenant utiliser:")
        print("  python test_custom_images.py --folder ./test_images")
        print("  ou")
        print("  ./test_custom_example.sh ./test_images")
    else:
        print("❌ Certaines dépendances manquent.")
        print("\nPour installer toutes les dépendances:")
        print("  pip install -r requirements.txt")
        print("\nOu individuellement:")
        print("  pip install torch torchvision numpy Pillow opencv-python tqdm")

if __name__ == "__main__":
    main()
