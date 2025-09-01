"""
MuSc Efficient Tester - Optimisé pour tests répétés
Permet de tester plusieurs images contre un jeu de référence pré-calculé
"""

from models.modules._RsCIN import RsCIN
from models.modules._MSM import MSM
from models.modules._LNAMD import LNAMD
import models.backbone._backbones as _backbones
import models.backbone.open_clip as open_clip
import os
import sys
import glob
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
import PIL.Image as Image
import time
import warnings

# Configuration du path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '.'))
sys.path.insert(0, parent_dir)
sys.path.append('./models/backbone')

# Imports spécifiques au projet


warnings.filterwarnings("ignore")

# Constantes
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class MuScEfficientTester:
    """
    Testeur MuSc optimisé pour des tests répétés.
    
    Usage:
    1. Initialiser avec les images de référence
    2. Appeler get_anomaly_map() pour chaque nouvelle image
    """

    def __init__(self,
                 reference_folder,
                 model_name='ViT-L-14-336',
                 pretrained='openai',
                 image_size=512,
                 feature_layers=[5, 11, 17, 23],
                 r_list=[1, 3, 5],
                 device=0):
        """
        Initialise le testeur avec les images de référence
        
        Args:
            reference_folder: Dossier contenant les images de référence
            model_name: Nom du modèle backbone
            pretrained: Dataset de pré-entraînement
            image_size: Taille de redimensionnement
            feature_layers: Couches de features à extraire
            r_list: Degrés d'agrégation pour LNAMD
            device: GPU device ID
        """
        self.model_name = model_name
        self.pretrained = pretrained
        self.image_size = image_size
    # self.features_list sera défini après le chargement du backbone
        self.r_list = r_list
        self.device = torch.device(
            f"cuda:{device}" if torch.cuda.is_available() else "cpu")

        print(f"Initialisation MuSc Efficient Tester sur {self.device}")

        # Charger le modèle

        self.load_backbone()

        # Correction: ajuster features_list selon le nombre de blocs du modèle DINO ou DINOV2
        if 'dino' in self.model_name or 'dinov2' in self.model_name:
            num_blocks = len(self.dino_model.blocks)
            self.features_list = [layer+1 for layer in feature_layers if (layer+1) <= num_blocks]
            if len(self.features_list) < len(feature_layers):
                print(f"[MuSc] Certaines couches demandées dépassent la profondeur du modèle {self.model_name} ({num_blocks} blocs). Utilisation de {self.features_list}")
        else:
            self.features_list = [layer+1 for layer in feature_layers]

        self.setup_transforms()

        # Variables pour stocker les données de référence
        self.reference_features = None
        self.reference_class_tokens = None
        self.reference_Z_layers = None
        self.lnamd_models = {}
        self.is_initialized = False

        # Charger les images de référence
        print(f"Chargement des images de référence depuis: {reference_folder}")
        self.load_reference_images(reference_folder)

    def load_backbone(self):
        """Charge le modèle backbone"""
        if 'dino' in self.model_name:
            self.dino_model = _backbones.load(self.model_name)
            self.dino_model.to(self.device)
            self.preprocess = None
            print(f"Modèle DINO chargé: {self.model_name}")
        else:
            self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.model_name, self.image_size, pretrained=self.pretrained)
            self.clip_model.to(self.device)
            print(f"Modèle CLIP chargé: {self.model_name}")

    def setup_transforms(self):
        """Configure les transformations d'images"""
        if self.preprocess is None:
            resize_size = self.image_size[0] if isinstance(
                self.image_size, (tuple, list)) else self.image_size
            self.transform_img = transforms.Compose([
                transforms.Resize(resize_size),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:
            self.transform_img = self.preprocess

    def load_reference_images(self, folder_path):
        """
        Charge et traite les images de référence une seule fois
        
        Args:
            folder_path: Chemin vers le dossier d'images de référence
        """
        print("Chargement des images de référence...")

        # Charger les images
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
        image_paths = []
        for ext in extensions:
            image_paths.extend(glob.glob(os.path.join(folder_path, ext)))
            image_paths.extend(
                glob.glob(os.path.join(folder_path, ext.upper())))

        image_paths.sort()

        if len(image_paths) < 1:
            raise ValueError(f"Aucune image trouvée dans {folder_path}")

        print(f"Trouvé {len(image_paths)} images de référence")

        # Charger et transformer les images
        images = []
        for img_path in image_paths:
            try:
                img = Image.open(img_path).convert("RGB")
                img_tensor = self.transform_img(img)
                images.append(img_tensor)
            except Exception as e:
                print(f"Erreur lors du chargement de {img_path}: {e}")

        if len(images) == 0:
            raise ValueError("Aucune image valide trouvée!")

        print(f"Images de référence chargées: {len(images)}")

        # Extraire les features des images de référence
        print("Extraction des features de référence...")
        start_time = time.time()

        self.reference_class_tokens = []
        reference_patch_tokens = []

        # Traitement par batch pour optimiser
        batch_size = 4
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i+batch_size]
            batch_tensor = torch.stack(batch_images).to(self.device)

            with torch.no_grad(), torch.cuda.amp.autocast():
                if 'dinov2' in self.model_name:
                    patch_tokens = self.dino_model.get_intermediate_layers(
                        x=batch_tensor,
                        n=[layer-1 for layer in self.features_list],
                        return_class_token=False
                    )
                    image_features = self.dino_model(batch_tensor)
                    patch_tokens = [patch_tokens[layer].cpu()
                                    for layer in range(len(self.features_list))]
                    fake_cls = [torch.zeros_like(p)[:, 0:1, :]
                                for p in patch_tokens]
                    patch_tokens = [torch.cat([fake_cls[i], patch_tokens[i]], dim=1)
                                    for i in range(len(patch_tokens))]

                elif 'dino' in self.model_name:
                    patch_tokens_all = self.dino_model.get_intermediate_layers(
                        x=batch_tensor, n=max(self.features_list))
                    image_features = self.dino_model(batch_tensor)
                    patch_tokens = [patch_tokens_all[layer-1].cpu()
                                    for layer in self.features_list]

                else:  # CLIP
                    image_features, patch_tokens = self.clip_model.encode_image(
                        batch_tensor, self.features_list)
                    image_features /= image_features.norm(dim=-1, keepdim=True)
                    patch_tokens = [patch_tokens[layer].cpu()
                                    for layer in range(len(self.features_list))]

            # Stocker les features de classe
            batch_class_tokens = [image_features[bi].squeeze().cpu().numpy()
                                  for bi in range(image_features.shape[0])]
            self.reference_class_tokens.extend(batch_class_tokens)
            reference_patch_tokens.append(patch_tokens)

        end_time = time.time()
        print(f"Features extraites en {end_time-start_time:.2f}s")

        # Pré-calculer les features agrégées avec LNAMD
        print("Pré-calcul des features agrégées...")
        self._precompute_aggregated_features(reference_patch_tokens)

        self.is_initialized = True
        print("✅ Initialisation terminée - prêt pour les tests!")

    def _precompute_aggregated_features(self, patch_tokens_list):
        """
        Pré-calcule les features agrégées avec LNAMD pour les images de référence
        
        Args:
            patch_tokens_list: Liste des patch tokens extraits
        """
        feature_dim = patch_tokens_list[0][0].shape[-1]

        # Initialiser les modèles LNAMD pour chaque degré d'agrégation
        for r in self.r_list:
            self.lnamd_models[r] = LNAMD(
                device=self.device,
                r=r,
                feature_dim=feature_dim,
                feature_layer=self.features_list
            )

        # Pour chaque degré d'agrégation, calculer les features
        self.reference_Z_layers = {}

        for r in self.r_list:
            print(f"Pré-calcul LNAMD-{r}...")
            Z_layers_r = {}

            for batch_idx, patch_tokens in enumerate(patch_tokens_list):
                patch_tokens = [p.to(self.device) for p in patch_tokens]

                with torch.no_grad(), torch.cuda.amp.autocast():
                    features = self.lnamd_models[r]._embed(patch_tokens)
                    features /= features.norm(dim=-1, keepdim=True)

                    for layer in range(len(self.features_list)):
                        layer_key = f"{r}_{layer}"
                        if layer_key not in Z_layers_r:
                            Z_layers_r[layer_key] = []
                        Z_layers_r[layer_key].append(features[:, :, layer, :])

            # Concaténer toutes les features de référence mais les garder sur CPU pour économiser la mémoire
            for layer_key in Z_layers_r:
                Z_layers_r[layer_key] = torch.cat(
                    Z_layers_r[layer_key], dim=0).cpu()

            self.reference_Z_layers[r] = Z_layers_r

    def get_anomaly_map(self, image_path_or_tensor):
        """
        Calcule la carte d'anomalie pour une nouvelle image
        
        Args:
            image_path_or_tensor: Chemin vers l'image ou tensor d'image
            
        Returns:
            anomaly_map: Carte d'anomalie (H, W)
            anomaly_score: Score d'anomalie global
        """
        if not self.is_initialized:
            raise RuntimeError(
                "Le testeur n'est pas initialisé! Appelez d'abord load_reference_images()")

        # Charger et transformer l'image
        if isinstance(image_path_or_tensor, str):
            img = Image.open(image_path_or_tensor).convert("RGB")
            img_tensor = self.transform_img(img).unsqueeze(
                0)  # Ajouter dimension batch
        else:
            img_tensor = image_path_or_tensor.unsqueeze(0) if len(
                image_path_or_tensor.shape) == 3 else image_path_or_tensor

        img_tensor = img_tensor.to(self.device)

        # Extraire les features de la nouvelle image
        with torch.no_grad(), torch.cuda.amp.autocast():
            if 'dinov2' in self.model_name:
                patch_tokens = self.dino_model.get_intermediate_layers(
                    x=img_tensor,
                    n=[layer-1 for layer in self.features_list],
                    return_class_token=False
                )
                image_features = self.dino_model(img_tensor)
                patch_tokens = [patch_tokens[layer].cpu()
                                for layer in range(len(self.features_list))]
                fake_cls = [torch.zeros_like(p)[:, 0:1, :]
                            for p in patch_tokens]
                patch_tokens = [torch.cat([fake_cls[i], patch_tokens[i]], dim=1)
                                for i in range(len(patch_tokens))]

            elif 'dino' in self.model_name:
                patch_tokens_all = self.dino_model.get_intermediate_layers(
                    x=img_tensor, n=max(self.features_list))
                image_features = self.dino_model(img_tensor)
                patch_tokens = [patch_tokens_all[layer-1].cpu()
                                for layer in self.features_list]

            else:  # CLIP
                image_features, patch_tokens = self.clip_model.encode_image(
                    img_tensor, self.features_list)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                patch_tokens = [patch_tokens[layer].cpu()
                                for layer in range(len(self.features_list))]

        # Extraire le class token pour RsCIN
        new_class_token = image_features[0].squeeze().cpu().numpy()

        # Calculer les anomaly maps pour chaque degré d'agrégation
        anomaly_maps_r = []

        for r in self.r_list:
            # Agréger les features de la nouvelle image
            patch_tokens_device = [p.to(self.device) for p in patch_tokens]

            with torch.no_grad(), torch.cuda.amp.autocast():
                new_features = self.lnamd_models[r]._embed(patch_tokens_device)
                new_features /= new_features.norm(dim=-1, keepdim=True)
                # S'assurer que new_features reste sur GPU
                new_features = new_features.to(self.device)

            # MSM pour chaque couche
            anomaly_maps_l = []

            for layer in range(len(self.features_list)):
                layer_key = f"{r}_{layer}"

                # Features de référence pour cette couche (transférer du CPU vers GPU quand nécessaire)
                Z_ref = self.reference_Z_layers[r][layer_key].to(
                    self.device)  # (N_ref, L, C)

                # Features de la nouvelle image pour cette couche (déjà sur GPU)
                Z_new = new_features[:, :, layer, :]  # (1, L, C)

                # Concaténer pour le mutual scoring
                Z_combined = torch.cat(
                    [Z_new, Z_ref], dim=0)  # (N_ref+1, L, C)

                # Calculer les scores d'anomalie (seulement pour la première image)
                anomaly_map_layer = self._compute_single_anomaly_scores(
                    Z_combined, 0)
                anomaly_maps_l.append(anomaly_map_layer)

                # Libérer la mémoire GPU
                del Z_ref
                torch.cuda.empty_cache()

            # Moyenne des couches
            anomaly_map_r = torch.mean(torch.stack(anomaly_maps_l), dim=0)
            anomaly_maps_r.append(anomaly_map_r)

        # Moyenne des degrés d'agrégation
        anomaly_map_final = torch.mean(torch.stack(anomaly_maps_r), dim=0)

        # Interpolation vers la taille d'image
        L = anomaly_map_final.shape[0]
        H = int(np.sqrt(L))
        anomaly_map_resized = F.interpolate(
            anomaly_map_final.view(1, 1, H, H),
            size=self.image_size,
            mode='bilinear',
            align_corners=True
        ).squeeze().cpu().numpy()

        # Calculer le score global avec RsCIN
        anomaly_score_global = anomaly_map_resized.max()

        # Combiner avec les class tokens de référence pour RsCIN
        all_class_tokens = self.reference_class_tokens + [new_class_token]
        # Seule la nouvelle image a un score
        ac_scores = [anomaly_score_global] + \
            [0] * len(self.reference_class_tokens)

        k_score = [1, 2, 3]
        refined_scores = RsCIN(np.array(ac_scores),
                               all_class_tokens, k_list=k_score)
        refined_score = refined_scores[0]  # Score de la nouvelle image

        return anomaly_map_resized, refined_score

    def _compute_single_anomaly_scores(self, Z, target_idx, topmin_min=0, topmin_max=0.3):
        """
        Calcule les scores d'anomalie pour une seule image cible
        
        Args:
            Z: Features combinées (target + références) de shape (N, L, C)
            target_idx: Index de l'image cible (généralement 0)
            
        Returns:
            anomaly_scores: Scores d'anomalie pour chaque patch de l'image cible
        """
        image_num, patch_num, c = Z.shape

        # Features de l'image cible
        Z_target = Z[target_idx:target_idx+1]  # (1, L, C)

        # Features de référence (exclure l'image cible)
        if target_idx == 0:
            # Si c'est la première image, prendre tout le reste
            Z_ref = Z[1:]  # (N-1, L, C)
        else:
            # Sinon, concaténer avant et après l'index cible
            Z_ref = torch.cat(
                [Z[:target_idx], Z[target_idx+1:]], dim=0)  # (N-1, L, C)

        # Calculer les distances pour chaque patch
        patch_scores = torch.cdist(
            Z_target, Z_ref.reshape(-1, c)).reshape(patch_num, image_num-1, patch_num)
        patch_scores = torch.min(patch_scores, -1)[0]  # (L, N-1)

        # Moyenne intervalaire
        k_max = topmin_max
        k_min = topmin_min
        if k_max < 1:
            k_max = int(patch_scores.shape[1] * k_max)
        if k_min < 1:
            k_min = int(patch_scores.shape[1] * k_min)
        if k_max < k_min:
            k_max, k_min = k_min, k_max

        if k_max > 0:
            vals, _ = torch.topk(patch_scores.float(),
                                 k_max, largest=False, sorted=True)
            if k_max - k_min > 0:
                vals, _ = torch.topk(
                    vals.float(), k_max-k_min, largest=True, sorted=True)
            anomaly_scores = torch.mean(vals, dim=1)
        else:
            anomaly_scores = torch.mean(patch_scores, dim=1)

        return anomaly_scores

    def test_single_image(self, image_path, save_visualization=True, output_dir="./output_single"):
        """
        Méthode de convenance pour tester une seule image avec visualisation
        
        Args:
            image_path: Chemin vers l'image à tester
            save_visualization: Sauvegarder la visualisation
            output_dir: Dossier de sortie
            
        Returns:
            dict: Résultats avec anomaly_map, score, etc.
        """
        anomaly_map, anomaly_score = self.get_anomaly_map(image_path)

        results = {
            'image_path': image_path,
            'anomaly_map': anomaly_map,
            'anomaly_score': anomaly_score
        }

        if save_visualization:
            self._save_visualization(
                image_path, anomaly_map, anomaly_score, output_dir)

        return results

    def _save_visualization(self, image_path, anomaly_map, anomaly_score, output_dir):
        """Sauvegarde la visualisation"""
        import cv2

        os.makedirs(output_dir, exist_ok=True)

        img_name = os.path.basename(image_path)
        name_without_ext = os.path.splitext(img_name)[0]

        # Image originale
        original_img = cv2.imread(image_path)
        original_img = cv2.resize(
            original_img, (self.image_size, self.image_size))

        # Carte d'anomalie
        def normalize_01(img):
            return (img - img.min()) / (img.max() - img.min())

        anomaly_map_norm = normalize_01(anomaly_map) * 255
        anomaly_map_colored = cv2.applyColorMap(
            anomaly_map_norm.astype(np.uint8), cv2.COLORMAP_JET)

        # Superposition
        overlay = cv2.addWeighted(
            original_img, 0.6, anomaly_map_colored, 0.4, 0)

        # Sauvegarder
        save_path_original = os.path.join(
            output_dir, f"{name_without_ext}_original.jpg")
        save_path_anomaly = os.path.join(
            output_dir, f"{name_without_ext}_anomaly_map.jpg")
        save_path_overlay = os.path.join(
            output_dir, f"{name_without_ext}_overlay.jpg")

        cv2.imwrite(save_path_original, original_img)
        cv2.imwrite(save_path_anomaly, anomaly_map_colored)
        cv2.imwrite(save_path_overlay, overlay)

        print(
            f"Score: {anomaly_score:.4f} - Visualisations sauvées dans {output_dir}")


def example_usage():
    """Exemple d'utilisation"""

    # 1. Initialiser avec les images de référence (une seule fois)
    print("=== Exemple d'utilisation MuSc Efficient Tester ===")

    reference_folder = "./reference_images"  # Dossier avec vos images de référence
    test_images = ["./test1.jpg", "./test2.jpg",
                   "./test3.jpg"]  # Images à tester

    if not os.path.exists(reference_folder):
        print(
            f"Créez d'abord le dossier {reference_folder} avec vos images de référence")
        return

    # Initialisation (calculs lourds une seule fois)
    tester = MuScEfficientTester(
        reference_folder=reference_folder,
        model_name='ViT-L-14-336',
        device=0
    )

    # 2. Tester plusieurs images (rapide)
    for test_image in test_images:
        if os.path.exists(test_image):
            print(f"\nTest de {test_image}")

            # Calcul rapide de l'anomaly map
            anomaly_map, score = tester.get_anomaly_map(test_image)

            print(f"Score d'anomalie: {score:.4f}")
            print(f"Taille de l'anomaly map: {anomaly_map.shape}")

            # Ou utiliser test_single_image pour avoir la visualisation
            # results = tester.test_single_image(test_image)


if __name__ == "__main__":
    example_usage()
