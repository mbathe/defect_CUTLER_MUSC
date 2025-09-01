#!/usr/bin/env python3
"""
Script de test rapide pour vérifier les corrections du MuSc Efficient Tester
"""

import os
import sys
import torch

# Ajouter le chemin du projet
sys.path.append('.')

def test_device_compatibility():
    """Test simple de compatibilité device"""
    
    print("=== Test de compatibilité device ===")
    
    # Vérifier CUDA
    if torch.cuda.is_available():
        print(f"✅ CUDA disponible - {torch.cuda.device_count()} GPU(s)")
        device = torch.device("cuda:0")
    else:
        print("⚠️  CUDA non disponible - utilisation CPU")
        device = torch.device("cpu")
    
    # Test de base des tenseurs
    try:
        # Créer des tenseurs de test
        tensor_cpu = torch.randn(5, 10, 256)
        tensor_gpu = tensor_cpu.to(device)
        
        # Test de concaténation
        combined = torch.cat([tensor_gpu, tensor_gpu], dim=0)
        print(f"✅ Test concaténation: {combined.shape} sur {combined.device}")
        
        # Test transfert CPU->GPU->CPU
        back_to_cpu = combined.cpu()
        back_to_gpu = back_to_cpu.to(device)
        print(f"✅ Test transferts: CPU->GPU->CPU OK")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur dans les tests: {e}")
        return False

def quick_tester_test():
    """Test rapide du MuScEfficientTester avec données factices"""
    
    print("\n=== Test MuScEfficientTester ===")
    
    # Vérifier que les dossiers existent
    ref_folder = "./reference_images"
    test_folder = "./test_images"
    
    if not os.path.exists(ref_folder):
        print(f"❌ Dossier manquant: {ref_folder}")
        print("   Exécutez: python example_efficient_usage.py --setup")
        return False
        
    if not os.path.exists(test_folder):
        print(f"❌ Dossier manquant: {test_folder}")
        print("   Exécutez: python example_efficient_usage.py --setup")
        return False
    
    # Compter les images
    ref_images = [f for f in os.listdir(ref_folder) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    test_images = [f for f in os.listdir(test_folder) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    print(f"📊 Images de référence: {len(ref_images)}")
    print(f"📊 Images de test: {len(test_images)}")
    
    if len(ref_images) == 0:
        print("❌ Pas d'images de référence")
        return False
        
    if len(test_images) == 0:
        print("❌ Pas d'images de test")
        return False
    
    # Test du tester
    try:
        from musc_efficient_tester import MuScEfficientTester
        
        print("🚀 Initialisation du testeur...")
        tester = MuScEfficientTester(
            reference_folder=ref_folder,
            model_name='ViT-L-14-336',
            image_size=224,  # Plus petit pour le test
            device=0 if torch.cuda.is_available() else -1
        )
        print("✅ Initialisation réussie")
        
        # Test sur une image
        test_image = os.path.join(test_folder, test_images[0])
        print(f"🧪 Test sur: {test_images[0]}")
        
        anomaly_map, score = tester.get_anomaly_map(test_image)
        
        print(f"✅ Test réussi!")
        print(f"   Score: {score:.4f}")
        print(f"   Anomaly map shape: {anomaly_map.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur dans le testeur: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Test principal"""
    
    print("🧪 DIAGNOSTIC MuSc Efficient Tester")
    print("=" * 50)
    
    # Test 1: Compatibilité device
    device_ok = test_device_compatibility()
    
    # Test 2: Testeur complet
    if device_ok:
        tester_ok = quick_tester_test()
    else:
        print("⏭️  Skipping tester test (device issues)")
        tester_ok = False
    
    # Résumé
    print("\n" + "=" * 50)
    print("📋 RÉSUMÉ DES TESTS")
    print("=" * 50)
    
    if device_ok:
        print("✅ Compatibilité device: OK")
    else:
        print("❌ Compatibilité device: ÉCHEC")
    
    if tester_ok:
        print("✅ MuScEfficientTester: OK")
        print("\n🎉 Tout fonctionne! Vous pouvez utiliser:")
        print("   python example_efficient_usage.py")
    else:
        print("❌ MuScEfficientTester: ÉCHEC")
        print("\n🔧 Actions suggérées:")
        print("   1. Vérifiez les dépendances: python check_dependencies.py")
        print("   2. Créez les dossiers: python example_efficient_usage.py --setup")
        print("   3. Ajoutez des images dans les dossiers")

if __name__ == "__main__":
    main()
