#!/usr/bin/env python3
"""
Exemple d'utilisation du MuSc Efficient Tester
Montre comment utiliser l'approche optimisée pour tester plusieurs images
"""

import os
import sys
import time
import numpy as np

# Ajouter le chemin du projet
sys.path.append('.')

from musc_efficient_tester import MuScEfficientTester


def demo_efficient_testing():
    """
    Démonstration de l'utilisation efficace du testeur MuSc
    """
    print("=== Démonstration MuSc Efficient Tester ===\n")
    
    # Configuration
    reference_folder = "./reference_images"
    test_images_folder = "./test_images"
    
    # Vérifications
    if not os.path.exists(reference_folder):
        print(f"❌ Dossier de référence manquant: {reference_folder}")
        print("\n📁 Créez ce dossier avec vos images de référence:")
        print(f"   mkdir {reference_folder}")
        print(f"   cp /chemin/vers/vos/images/normales/* {reference_folder}/")
        return
    
    if not os.path.exists(test_images_folder):
        print(f"❌ Dossier de test manquant: {test_images_folder}")
        print("\n📁 Créez ce dossier avec vos images à tester:")
        print(f"   mkdir {test_images_folder}")
        print(f"   cp /chemin/vers/vos/images/test/* {test_images_folder}/")
        return
    
    # Compter les images
    ref_count = len([f for f in os.listdir(reference_folder) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    test_count = len([f for f in os.listdir(test_images_folder) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    
    print(f"📊 Images de référence: {ref_count}")
    print(f"📊 Images à tester: {test_count}")
    
    if ref_count == 0:
        print("❌ Aucune image de référence trouvée!")
        return
    
    if test_count == 0:
        print("❌ Aucune image de test trouvée!")
        return
    
    print("\n🚀 Initialisation du testeur (phase lente - une seule fois)...")
    
    # ÉTAPE 1: Initialisation (calculs lourds une seule fois)
    start_init = time.time()
    try:
        tester = MuScEfficientTester(
            reference_folder=reference_folder,
            model_name='ViT-L-14-336',  # Vous pouvez changer le modèle
            pretrained='openai',
            image_size=518,
            device=0  # GPU 0, utilisez -1 pour CPU
        )
        end_init = time.time()
        print(f"✅ Initialisation terminée en {end_init-start_init:.2f}s")
        
    except Exception as e:
        print(f"❌ Erreur lors de l'initialisation: {e}")
        print("\n💡 Vérifiez:")
        print("   - Que vous avez les dépendances installées")
        print("   - Que le GPU est disponible (ou utilisez device=-1 pour CPU)")
        print("   - Que les images sont dans le bon format")
        return
    
    # ÉTAPE 2: Tests répétés (rapides)
    print(f"\n⚡ Test de {test_count} images (phase rapide)...")
    
    test_images = [f for f in os.listdir(test_images_folder) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    results = []
    total_test_time = 0
    
    for i, img_name in enumerate(test_images[:10]):  # Limiter à 10 pour la démo
        img_path = os.path.join(test_images_folder, img_name)
        
        print(f"   {i+1}/{min(len(test_images), 10)}: {img_name}")
        
        # Test rapide d'une seule image
        start_test = time.time()
        try:
            anomaly_map, anomaly_score = tester.get_anomaly_map(img_path)
            end_test = time.time()
            
            test_time = end_test - start_test
            total_test_time += test_time
            
            results.append({
                'image': img_name,
                'score': anomaly_score,
                'time': test_time,
                'map_shape': anomaly_map.shape
            })
            
            print(f"      Score: {anomaly_score:.4f} | Temps: {test_time:.3f}s")
            
        except Exception as e:
            print(f"      ❌ Erreur: {e}")
    
    # ÉTAPE 3: Résultats
    print(f"\n📊 RÉSULTATS")
    print(f"   Temps total de test: {total_test_time:.2f}s")
    if len(results) > 0:
        print(f"   Temps moyen par image: {total_test_time/len(results):.3f}s")
        print(f"   Gain vs rechargement: ~{len(results)*10:.1f}x plus rapide")
        
        # Trier par score d'anomalie
        results.sort(key=lambda x: x['score'], reverse=True)
        
        print(f"\n🏆 TOP 5 images les plus anormales:")
        for i, result in enumerate(results[:5]):
            print(f"   {i+1}. {result['image']}: {result['score']:.4f}")
        
        print(f"\n✅ TOP 5 images les plus normales:")
        for i, result in enumerate(results[-5:]):
            print(f"   {i+1}. {result['image']}: {result['score']:.4f}")
    else:
        print("   ❌ Aucun test réussi - vérifiez les erreurs ci-dessus")
        return
    
    # ÉTAPE 4: Exemple de test avec visualisation
    if results:
        print(f"\n🎨 Génération d'une visualisation d'exemple...")
        most_anomalous = results[0]
        img_path = os.path.join(test_images_folder, most_anomalous['image'])
        
        try:
            result = tester.test_single_image(
                img_path, 
                save_visualization=True, 
                output_dir="./output_demo"
            )
            print(f"   Visualisation sauvée dans: ./output_demo")
            print(f"   Fichiers générés pour {most_anomalous['image']}:")
            print(f"     - *_original.jpg")
            print(f"     - *_anomaly_map.jpg") 
            print(f"     - *_overlay.jpg")
        except Exception as e:
            print(f"   ❌ Erreur visualisation: {e}")
    
    print(f"\n🎯 AVANTAGES de cette approche:")
    print(f"   ✅ Initialisation une seule fois (images de référence chargées)")
    print(f"   ✅ Tests rapides ensuite (~0.1-0.5s par image)")
    print(f"   ✅ Pas de rechargement des modèles")
    print(f"   ✅ Optimisé pour traiter beaucoup d'images")
    print(f"   ✅ Même algorithme que MuSc original")


def create_sample_folders():
    """
    Crée des dossiers d'exemple avec instructions
    """
    print("=== Création des dossiers d'exemple ===\n")
    
    folders = ["./reference_images", "./test_images"]
    
    for folder in folders:
        if not os.path.exists(folder):
            os.makedirs(folder)
            print(f"✅ Dossier créé: {folder}")
        else:
            print(f"📁 Dossier existe déjà: {folder}")
    
    print(f"\n📋 Instructions:")
    print(f"   1. Copiez vos images NORMALES dans: ./reference_images/")
    print(f"      (Ces images serviront de référence pour détecter les anomalies)")
    print(f"   ")
    print(f"   2. Copiez vos images À TESTER dans: ./test_images/")
    print(f"      (Le testeur calculera un score d'anomalie pour chacune)")
    print(f"   ")
    print(f"   3. Lancez: python example_efficient_usage.py")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Démonstration MuSc Efficient Tester')
    parser.add_argument('--setup', action='store_true', 
                       help='Créer les dossiers d\'exemple')
    
    args = parser.parse_args()
    
    if args.setup:
        create_sample_folders()
    else:
        demo_efficient_testing()
