#!/bin/bash

# Script d'exemple pour tester MuSc sur des images personnalisées
# 
# Usage: ./test_custom_example.sh [DOSSIER_IMAGES]
#
# Assurez-vous que votre dossier contient au moins 2 images pour le mutual scoring

# Configuration par défaut
DEFAULT_IMAGE_FOLDER="./test_images"
OUTPUT_FOLDER="./output_custom"
MODEL="ViT-L-14-336"
PRETRAINED="openai"
IMAGE_SIZE=518
BATCH_SIZE=4
DEVICE=0

# Utiliser le dossier fourni ou le dossier par défaut
IMAGE_FOLDER=${1:-$DEFAULT_IMAGE_FOLDER}

echo "=== Test MuSc sur images personnalisées ==="
echo "Dossier d'images: $IMAGE_FOLDER"
echo "Modèle: $MODEL"
echo "Taille d'image: $IMAGE_SIZE"
echo "Device GPU: $DEVICE"
echo ""

# Vérifier que le dossier existe
if [ ! -d "$IMAGE_FOLDER" ]; then
    echo "Erreur: Le dossier $IMAGE_FOLDER n'existe pas!"
    echo ""
    echo "Pour créer un dossier de test avec des images:"
    echo "  mkdir -p $DEFAULT_IMAGE_FOLDER"
    echo "  # Copier vos images dans $DEFAULT_IMAGE_FOLDER"
    echo ""
    echo "Puis relancer: ./test_custom_example.sh"
    exit 1
fi

# Compter les images
IMAGE_COUNT=$(find "$IMAGE_FOLDER" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.bmp" -o -iname "*.tiff" -o -iname "*.tif" \) | wc -l)

if [ $IMAGE_COUNT -lt 2 ]; then
    echo "Erreur: Il faut au moins 2 images pour le mutual scoring!"
    echo "Trouvé seulement $IMAGE_COUNT image(s) dans $IMAGE_FOLDER"
    exit 1
fi

echo "Trouvé $IMAGE_COUNT images à traiter..."
echo ""

# Lancer le test
python test_custom_images.py \
    --folder "$IMAGE_FOLDER" \
    --output "$OUTPUT_FOLDER" \
    --model "$MODEL" \
    --pretrained "$PRETRAINED" \
    --image_size $IMAGE_SIZE \
    --batch_size $BATCH_SIZE \
    --device $DEVICE

echo ""
echo "=== Test terminé ==="
if [ -d "$OUTPUT_FOLDER" ]; then
    echo "Résultats sauvegardés dans: $OUTPUT_FOLDER"
    echo ""
    echo "Fichiers générés:"
    echo "  - *_original.jpg : Images originales redimensionnées"
    echo "  - *_anomaly_map.jpg : Cartes de chaleur des anomalies"
    echo "  - *_overlay.jpg : Superposition des deux"
fi
