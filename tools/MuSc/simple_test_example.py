#!/usr/bin/env python3
"""
Exemple simple d'utilisation de MuSc pour tester des images personnalisées
"""

import os
import sys

# Ajouter le répertoire courant au path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def create_test_folder():
    """Créer un dossier de test avec des instructions"""
    test_folder = "./test_images"
    if not os.path.exists(test_folder):
        os.makedirs(test_folder)
        print(f"📁 Dossier créé: {test_folder}")
        print("   Copiez vos images dans ce dossier (au moins 2 images)")
        print("   Formats supportés: JPG, PNG, BMP, TIFF")
        return False
    else:
        # Compter les images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        images = []
        for ext in image_extensions:
            images.extend([f for f in os.listdir(test_folder) 
                          if f.lower().endswith(ext.lower())])
        
        if len(images) < 2:
            print(f"⚠️  Seulement {len(images)} image(s) trouvée(s) dans {test_folder}")
            print("   Il faut au moins 2 images pour le mutual scoring!")
            return False
        else:
            print(f"✅ {len(images)} image(s) trouvée(s) dans {test_folder}")
            return True

def run_simple_test():
    """Lancer un test simple avec les paramètres par défaut"""
    try:
        from test_custom_images import MuScCustomTester
        
        print("🔄 Initialisation du modèle MuSc...")
        print("   Modèle: ViT-L-14-336 (CLIP OpenAI)")
        print("   Taille d'image: 518x518")
        
        # Initialiser avec des paramètres simples
        tester = MuScCustomTester(
            model_name='ViT-L-14-336',
            pretrained='openai', 
            image_size=518,
            batch_size=2,  # Petit batch pour éviter les problèmes de mémoire
            device=0
        )
        
        print("✅ Modèle chargé avec succès!")
        print("\n🔍 Analyse des images...")
        
        # Tester le dossier
        results = tester.test_folder(
            folder_path='./test_images',
            output_dir='./output_simple_test',
            visualize=True
        )
        
        print("\n🎉 Test terminé avec succès!")
        print(f"📊 Résultats:")
        print(f"   - Score moyen: {results['mean_score']:.4f}")
        print(f"   - Score maximum: {results['max_score']:.4f}")
        print(f"   - Score minimum: {results['min_score']:.4f}")
        print(f"   - Visualisations: ./output_simple_test/")
        
        return True
        
    except ImportError as e:
        print(f"❌ Erreur d'import: {e}")
        print("   Vérifiez que vous êtes dans le répertoire MuSc")
        print("   et que toutes les dépendances sont installées.")
        print("   Lancez: python check_dependencies.py")
        return False
    except Exception as e:
        print(f"❌ Erreur lors du test: {e}")
        return False

def main():
    print("=== MuSc - Exemple Simple ===\n")
    
    # Vérifier/créer le dossier de test
    if not create_test_folder():
        print("\n💡 Une fois vos images copiées, relancez ce script.")
        return
    
    print("\n🚀 Lancement du test MuSc...")
    
    # Lancer le test
    if run_simple_test():
        print("\n✨ Test réussi! Consultez les visualisations générées.")
    else:
        print("\n❌ Le test a échoué. Vérifiez les dépendances et les images.")

if __name__ == "__main__":
    main()
