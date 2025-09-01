"""
MuSc Custom Image Testing
Adaptée pour tester sur des images personnalisées.
Basé sur le code original MuSc pour la détection d'anomalies zero-shot.
"""

import os
import sys
import argparse
import glob
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
import PIL.Image as Image
import cv2
import time
import warnings

# Ajouter les chemins nécessaires avant les imports spécifiques
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '.'))
sys.path.insert(0, parent_dir)
sys.path.append('./models/backbone')

# Imports spécifiques au projet (doivent être après la configuration du path)
try:
    import models.backbone.open_clip as open_clip
    import models.backbone._backbones as _backbones
    from models.modules._LNAMD import LNAMD
    from models.modules._MSM import MSM
    from models.modules._RsCIN import RsCIN
except ImportError as e:
    print(f"Erreur d'import: {e}")
    print("Assurez-vous d'être dans le répertoire MuSc et que tous les modules sont présents.")
    sys.exit(1)

warnings.filterwarnings("ignore")

# Constantes pour la normalisation des images
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class MuScCustomTester:
    def __init__(self, 
                 model_name='ViT-L-14-336',
                 pretrained='openai',
                 image_size=518,
                 batch_size=4,
                 feature_layers=[5, 11, 17, 23],
                 r_list=[1, 3, 5],
                 device=0):
        """
        Initialise le testeur MuSc pour images personnalisées
        
        Args:
            model_name: Nom du modèle backbone (ViT-L-14-336, etc.)
            pretrained: Dataset de pré-entraînement ('openai', 'laion400m_e31', etc.)
            image_size: Taille de redimensionnement des images
            batch_size: Taille du batch
            feature_layers: Couches de features à extraire
            r_list: Degrés d'agrégation pour LNAMD
            device: GPU device ID
        """
        self.model_name = model_name
        self.pretrained = pretrained
        self.image_size = image_size
        self.batch_size = batch_size
        self.features_list = [layer+1 for layer in feature_layers]
        self.r_list = r_list
        self.device = torch.device(f"cuda:{device}" if torch.cuda.is_available() else "cpu")
        
        print(f"Utilisation du device: {self.device}")
        self.load_backbone()
        self.setup_transforms()
        
    def load_backbone(self):
        """Charge le modèle backbone (CLIP ou DINO)"""
        if 'dino' in self.model_name:
            # DINO ou DINO_v2
            self.dino_model = _backbones.load(self.model_name)
            self.dino_model.to(self.device)
            self.preprocess = None
            print(f"Modèle DINO chargé: {self.model_name}")
        else:
            # CLIP
            self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.model_name, self.image_size, pretrained=self.pretrained)
            self.clip_model.to(self.device)
            print(f"Modèle CLIP chargé: {self.model_name}")
    
    def setup_transforms(self):
        """Configure les transformations d'images"""
        if self.preprocess is None:
            # Transformations pour DINO
            self.transform_img = transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:
            # Utilise les transformations CLIP
            self.transform_img = self.preprocess
    
    def load_images_from_folder(self, folder_path):
        """
        Charge toutes les images d'un dossier
        
        Args:
            folder_path: Chemin vers le dossier contenant les images
            
        Returns:
            images: Liste des tenseurs d'images
            image_paths: Liste des chemins d'images
        """
        # Extensions d'images supportées
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
        
        image_paths = []
        for ext in extensions:
            image_paths.extend(glob.glob(os.path.join(folder_path, ext)))
            image_paths.extend(glob.glob(os.path.join(folder_path, ext.upper())))
        
        image_paths.sort()
        print(f"Trouvé {len(image_paths)} images dans {folder_path}")
        
        if len(image_paths) < 2:
            raise ValueError("Il faut au moins 2 images pour effectuer le mutual scoring!")
        
        images = []
        valid_paths = []
        
        for img_path in image_paths:
            try:
                img = Image.open(img_path).convert("RGB")
                img_tensor = self.transform_img(img)
                images.append(img_tensor)
                valid_paths.append(img_path)
            except Exception as e:
                print(f"Erreur lors du chargement de {img_path}: {e}")
        
        return images, valid_paths
    
    def extract_features(self, images):
        """
        Extrait les features des images avec le backbone
        
        Args:
            images: Liste des tenseurs d'images
            
        Returns:
            patch_tokens_list: Liste des tokens de patches pour chaque batch
            class_tokens: Liste des tokens de classe pour chaque image
        """
        patch_tokens_list = []
        class_tokens = []
        
        # Traitement par batch
        for i in range(0, len(images), self.batch_size):
            batch_images = images[i:i+self.batch_size]
            batch_tensor = torch.stack(batch_images).to(self.device)
            
            with torch.no_grad(), torch.cuda.amp.autocast():
                if 'dinov2' in self.model_name:
                    patch_tokens = self.dino_model.get_intermediate_layers(
                        x=batch_tensor, 
                        n=[layer-1 for layer in self.features_list], 
                        return_class_token=False
                    )
                    image_features = self.dino_model(batch_tensor)
                    patch_tokens = [patch_tokens[layer].cpu() for layer in range(len(self.features_list))]
                    # Ajouter un faux token de classe pour la compatibilité
                    fake_cls = [torch.zeros_like(p)[:, 0:1, :] for p in patch_tokens]
                    patch_tokens = [torch.cat([fake_cls[i], patch_tokens[i]], dim=1) 
                                  for i in range(len(patch_tokens))]
                    
                elif 'dino' in self.model_name:
                    patch_tokens_all = self.dino_model.get_intermediate_layers(
                        x=batch_tensor, n=max(self.features_list))
                    image_features = self.dino_model(batch_tensor)
                    patch_tokens = [patch_tokens_all[layer-1].cpu() for layer in self.features_list]
                    
                else:  # CLIP
                    image_features, patch_tokens = self.clip_model.encode_image(
                        batch_tensor, self.features_list)
                    image_features /= image_features.norm(dim=-1, keepdim=True)
                    patch_tokens = [patch_tokens[layer].cpu() for layer in range(len(self.features_list))]
            
            # Extraire les features de classe pour chaque image du batch
            batch_class_tokens = [image_features[bi].squeeze().cpu().numpy() 
                                for bi in range(image_features.shape[0])]
            class_tokens.extend(batch_class_tokens)
            patch_tokens_list.append(patch_tokens)
        
        return patch_tokens_list, class_tokens
    
    def compute_anomaly_maps(self, patch_tokens_list, class_tokens):
        """
        Calcule les cartes d'anomalies avec LNAMD + MSM
        
        Args:
            patch_tokens_list: Tokens de patches extraits
            class_tokens: Tokens de classe pour RsCIN
            
        Returns:
            anomaly_maps: Cartes d'anomalies pour chaque image
            anomaly_scores: Scores d'anomalies pour chaque image
        """
        feature_dim = patch_tokens_list[0][0].shape[-1]
        anomaly_maps_r = torch.tensor([]).double()
        
        for r in self.r_list:
            print(f'Degré d\'agrégation LNAMD: {r}')
            start_time = time.time()
            
            # Initialiser LNAMD
            LNAMD_r = LNAMD(device=self.device, r=r, 
                          feature_dim=feature_dim, 
                          feature_layer=self.features_list)
            
            # Agréger les features par couche
            Z_layers = {}
            total_images = sum(len(batch[0]) for batch in patch_tokens_list)
            
            for im, patch_tokens in enumerate(patch_tokens_list):
                patch_tokens = [p.to(self.device) for p in patch_tokens]
                
                with torch.no_grad(), torch.cuda.amp.autocast():
                    features = LNAMD_r._embed(patch_tokens)
                    features /= features.norm(dim=-1, keepdim=True)
                    
                    for layer in range(len(self.features_list)):
                        if str(layer) not in Z_layers:
                            Z_layers[str(layer)] = []
                        Z_layers[str(layer)].append(features[:, :, layer, :])
            
            end_time = time.time()
            print(f'LNAMD-{r}: {(end_time-start_time)*1000/total_images:.2f}ms par image')
            
            # MSM pour chaque couche
            anomaly_maps_l = torch.tensor([]).double()
            start_time = time.time()
            
            for layer_key in Z_layers.keys():
                Z = torch.cat(Z_layers[layer_key], dim=0).to(self.device)  # (N, L, C)
                print(f'Mutual scoring couche-{layer_key}...')
                
                anomaly_maps_msm = MSM(Z=Z, device=self.device, 
                                     topmin_min=0, topmin_max=0.3)
                anomaly_maps_l = torch.cat((anomaly_maps_l, 
                                          anomaly_maps_msm.unsqueeze(0).cpu()), dim=0)
                torch.cuda.empty_cache()
            
            # Moyenne des couches
            anomaly_maps_l = torch.mean(anomaly_maps_l, 0)
            anomaly_maps_r = torch.cat((anomaly_maps_r, anomaly_maps_l.unsqueeze(0)), dim=0)
            
            end_time = time.time()
            print(f'MSM: {(end_time-start_time)*1000/total_images:.2f}ms par image')
        
        # Moyenne des degrés d'agrégation
        anomaly_maps_final = torch.mean(anomaly_maps_r, 0).to(self.device)
        
        # Interpolation vers la taille d'image
        B, L = anomaly_maps_final.shape
        H = int(np.sqrt(L))
        anomaly_maps_final = F.interpolate(
            anomaly_maps_final.view(B, 1, H, H),
            size=self.image_size, 
            mode='bilinear', 
            align_corners=True
        )
        
        anomaly_maps = anomaly_maps_final.cpu().numpy()
        
        # Calculer les scores d'anomalies avec RsCIN
        anomaly_scores = np.array(anomaly_maps).reshape(B, -1).max(-1)
        k_score = [1, 2, 3]  # Valeurs par défaut
        refined_scores = RsCIN(anomaly_scores, class_tokens, k_list=k_score)
        
        return anomaly_maps, refined_scores
    
    def visualize_results(self, image_paths, anomaly_maps, anomaly_scores, output_dir):
        """
        Sauvegarde les visualisations des résultats
        
        Args:
            image_paths: Chemins des images
            anomaly_maps: Cartes d'anomalies
            anomaly_scores: Scores d'anomalies
            output_dir: Dossier de sortie
        """
        os.makedirs(output_dir, exist_ok=True)
        
        def normalize_01(img):
            return (img - img.min()) / (img.max() - img.min())
        
        print("Génération des visualisations...")
        
        for i, (img_path, score) in enumerate(zip(image_paths, anomaly_scores)):
            img_name = os.path.basename(img_path)
            name_without_ext = os.path.splitext(img_name)[0]
            
            # Image originale
            original_img = cv2.imread(img_path)
            original_img = cv2.resize(original_img, (self.image_size, self.image_size))
            
            # Carte d'anomalie
            anomaly_map = anomaly_maps[i].squeeze()
            anomaly_map = normalize_01(anomaly_map) * 255
            anomaly_map = cv2.applyColorMap(anomaly_map.astype(np.uint8), cv2.COLORMAP_JET)
            
            # Superposition
            overlay = cv2.addWeighted(original_img, 0.6, anomaly_map, 0.4, 0)
            
            # Sauvegarder
            save_path_original = os.path.join(output_dir, f"{name_without_ext}_original.jpg")
            save_path_anomaly = os.path.join(output_dir, f"{name_without_ext}_anomaly_map.jpg")
            save_path_overlay = os.path.join(output_dir, f"{name_without_ext}_overlay.jpg")
            
            cv2.imwrite(save_path_original, original_img)
            cv2.imwrite(save_path_anomaly, anomaly_map)
            cv2.imwrite(save_path_overlay, overlay)
            
            print(f"Image: {img_name}, Score d'anomalie: {score:.4f}")
        
        print(f"Visualisations sauvegardées dans: {output_dir}")
    
    def test_folder(self, folder_path, output_dir=None, visualize=True):
        """
        Teste toutes les images d'un dossier
        
        Args:
            folder_path: Chemin vers le dossier d'images
            output_dir: Dossier de sortie (optionnel)
            visualize: Générer les visualisations
            
        Returns:
            results: Dictionnaire avec les résultats
        """
        print(f"Test des images dans: {folder_path}")
        
        # Charger les images
        images, image_paths = self.load_images_from_folder(folder_path)
        
        if len(images) == 0:
            raise ValueError("Aucune image valide trouvée!")
        
        print(f"Traitement de {len(images)} images...")
        
        # Extraire les features
        print("Extraction des features...")
        patch_tokens_list, class_tokens = self.extract_features(images)
        
        # Calculer les cartes d'anomalies
        print("Calcul des cartes d'anomalies...")
        anomaly_maps, anomaly_scores = self.compute_anomaly_maps(patch_tokens_list, class_tokens)
        
        # Préparer les résultats
        results = {
            'image_paths': image_paths,
            'anomaly_scores': anomaly_scores,
            'anomaly_maps': anomaly_maps,
            'mean_score': np.mean(anomaly_scores),
            'max_score': np.max(anomaly_scores),
            'min_score': np.min(anomaly_scores)
        }
        
        # Afficher les statistiques
        print("\n=== RÉSULTATS ===")
        print(f"Score moyen d'anomalie: {results['mean_score']:.4f}")
        print(f"Score maximum: {results['max_score']:.4f}")
        print(f"Score minimum: {results['min_score']:.4f}")
        
        # Trier par score décroissant
        sorted_indices = np.argsort(anomaly_scores)[::-1]
        print("\nImages triées par score d'anomalie (décroissant):")
        for i, idx in enumerate(sorted_indices):
            print(f"{i+1}. {os.path.basename(image_paths[idx])}: {anomaly_scores[idx]:.4f}")
        
        # Visualisations
        if visualize:
            if output_dir is None:
                output_dir = os.path.join("output_custom", os.path.basename(folder_path))
            self.visualize_results(image_paths, anomaly_maps, anomaly_scores, output_dir)
        
        return results


def main():
    parser = argparse.ArgumentParser(description='Test MuSc sur des images personnalisées')
    parser.add_argument('--folder', type=str, required=True,
                       help='Dossier contenant les images à tester')
    parser.add_argument('--output', type=str, default=None,
                       help='Dossier de sortie pour les visualisations')
    parser.add_argument('--model', type=str, default='ViT-L-14-336',
                       help='Modèle backbone à utiliser')
    parser.add_argument('--pretrained', type=str, default='openai',
                       help='Dataset de pré-entraînement')
    parser.add_argument('--image_size', type=int, default=518,
                       help='Taille de redimensionnement des images')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Taille du batch')
    parser.add_argument('--device', type=int, default=0,
                       help='GPU device ID')
    parser.add_argument('--no_vis', action='store_true',
                       help='Désactiver les visualisations')
    
    args = parser.parse_args()
    
    # Vérifier que le dossier existe
    if not os.path.exists(args.folder):
        raise ValueError(f"Le dossier {args.folder} n'existe pas!")
    
    # Initialiser le testeur
    tester = MuScCustomTester(
        model_name=args.model,
        pretrained=args.pretrained,
        image_size=args.image_size,
        batch_size=args.batch_size,
        device=args.device
    )
    
    # Tester
    try:
        tester.test_folder(
            folder_path=args.folder,
            output_dir=args.output,
            visualize=not args.no_vis
        )
        print("\nTest terminé avec succès!")
        
    except Exception as e:
        print(f"Erreur lors du test: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
