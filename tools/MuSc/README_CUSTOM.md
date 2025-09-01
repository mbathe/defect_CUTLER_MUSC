# MuSc - Test sur Images Personnalisées

Ce module vous permet de tester l'approche MuSc (ZERO-SHOT INDUSTRIAL ANOMALY CLASSIFICATION AND SEGMENTATION WITH MUTUAL SCORING OF UNLABELED IMAGES) sur vos propres images.

## Fonctionnement

MuSc utilise un mécanisme de **Mutual Scoring** qui compare chaque image aux autres images du jeu de test. C'est pourquoi il faut **au minimum 2 images** pour effectuer les tests.

### Composants clés :

1. **LNAMD** (Layer-wise Neighborhood Aggregation and Multi-scale Denoising) : Agrège les features à différentes échelles
2. **MSM** (Mutual Scoring Mechanism) : Compare chaque image aux autres pour détecter les anomalies
3. **RsCIN** (Refined score Classifier) : Raffine les scores avec une approche k-NN

## Installation

Assurez-vous d'avoir installé toutes les dépendances du projet MuSc original :

```bash
pip install -r requirements.txt
```

## Utilisation

### Méthode 1 : Script automatique (recommandé)

```bash
# Créer un dossier avec vos images
mkdir test_images
# Copier vos images dans test_images/

# Lancer le test
./test_custom_example.sh test_images
```

### Méthode 2 : Script Python direct

```bash
python test_custom_images.py --folder /chemin/vers/vos/images
```

### Options avancées

```bash
python test_custom_images.py \
    --folder /chemin/vers/images \
    --output /chemin/sortie \
    --model ViT-L-14-336 \
    --pretrained openai \
    --image_size 518 \
    --batch_size 4 \
    --device 0 \
    --no_vis  # pour désactiver les visualisations
```

## Modèles supportés

### Modèles CLIP :
- `ViT-B-32`, `ViT-B-16`, `ViT-B-16-plus-240`
- `ViT-L-14`, `ViT-L-14-336` (recommandé)

### Modèles DINO :
- `dino_vitbase8`, `dino_vitbase16`
- `dinov2_vitb14`, `dinov2_vitl14`

### Pré-entraînements :
- `openai` (pour modèles CLIP OpenAI)
- `laion400m_e31`, `laion400m_e32` (pour modèles LAION)

## Structure des résultats

Le script génère les fichiers suivants pour chaque image :

```
output_custom/
├── nom_image_original.jpg      # Image redimensionnée
├── nom_image_anomaly_map.jpg   # Carte de chaleur des anomalies
└── nom_image_overlay.jpg       # Superposition des deux
```

## Interprétation des résultats

- **Score d'anomalie** : Plus le score est élevé, plus l'image est considérée comme anormale
- **Carte de chaleur** : 
  - Rouge/Jaune : Zones très anormales
  - Vert/Bleu : Zones normales
- **Classement** : Les images sont triées par score décroissant

## Exemple d'utilisation

```python
from test_custom_images import MuScCustomTester

# Initialiser le testeur
tester = MuScCustomTester(
    model_name='ViT-L-14-336',
    pretrained='openai',
    image_size=518,
    device=0
)

# Tester un dossier
results = tester.test_folder(
    folder_path='./mes_images',
    output_dir='./resultats',
    visualize=True
)

# Accéder aux résultats
print(f"Score moyen: {results['mean_score']}")
print(f"Image la plus anormale: {results['image_paths'][0]}")
```

## Conseils d'utilisation

1. **Nombre d'images** : Plus vous avez d'images (10-50+), plus les résultats seront fiables
2. **Cohérence** : Utilisez des images de même type/domaine pour de meilleurs résultats
3. **Résolution** : Les images seront redimensionnées automatiquement
4. **Formats supportés** : JPG, JPEG, PNG, BMP, TIFF

## Limitations

- Nécessite au moins 2 images pour fonctionner
- Les résultats dépendent de la variabilité des images dans le jeu de test
- Plus adapté aux images industrielles/techniques (domaine d'origine de MuSc)

## Troubleshooting

### Erreur "Module not found"
```bash
# Assurez-vous d'être dans le répertoire MuSc
cd /chemin/vers/MuSc
python test_custom_images.py --folder ./test_images
```

### Mémoire GPU insuffisante
```bash
# Réduire la taille du batch
python test_custom_images.py --folder ./test_images --batch_size 1
```

### Images non détectées
Vérifiez que vos images ont les extensions supportées : `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.tif`
