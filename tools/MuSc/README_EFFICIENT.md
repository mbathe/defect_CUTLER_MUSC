# 🚀 MuSc Efficient Tester - Guide d'utilisation

Cette version optimisée de MuSc vous permet de tester **efficacement plusieurs images** contre un jeu de référence, **sans recalculer** les mêmes données à chaque fois.

## 🎯 Principe

1. **Une seule fois** : Charger les images de référence et calculer toutes les statistiques
2. **À chaque test** : Calculer rapidement l'anomaly_map d'une nouvelle image en la comparant aux références pré-calculées
3. **Gain de temps** : ~10-100x plus rapide pour tester plusieurs images

## 📁 Structure requise

```
votre_projet/
├── reference_images/          # Images NORMALES de référence
│   ├── normal_001.jpg
│   ├── normal_002.jpg
│   └── ...
├── test_images/              # Images à tester
│   ├── test_001.jpg
│   ├── test_002.jpg
│   └── ...
└── musc_efficient_tester.py  # Le script principal
```

## 🚀 Utilisation

### Option 1 : Exemple automatique

```bash
# Créer les dossiers
python example_efficient_usage.py --setup

# Copier vos images dans les dossiers créés
cp /chemin/vers/images/normales/* ./reference_images/
cp /chemin/vers/images/test/* ./test_images/

# Lancer la démonstration
python example_efficient_usage.py
```

### Option 2 : Code Python direct

```python
from musc_efficient_tester import MuScEfficientTester

# 1. INITIALISATION (une seule fois - calculs lourds)
tester = MuScEfficientTester(
    reference_folder="./reference_images",
    model_name='ViT-L-14-336',
    device=0
)

# 2. TESTS RÉPÉTÉS (rapides)
# Test d'une image avec juste l'anomaly_map
anomaly_map, score = tester.get_anomaly_map("./test_images/image1.jpg")
print(f"Score: {score:.4f}")
print(f"Anomaly map shape: {anomaly_map.shape}")  # (518, 518)

# Test avec visualisation
results = tester.test_single_image(
    "./test_images/image1.jpg",
    save_visualization=True,
    output_dir="./output"
)

# Tester plusieurs images en boucle (RAPIDE!)
for img_path in ["img1.jpg", "img2.jpg", "img3.jpg"]:
    anomaly_map, score = tester.get_anomaly_map(img_path)
    print(f"{img_path}: {score:.4f}")
```

## 📊 Ce que vous obtenez

### `get_anomaly_map(image_path)`
- **Returns** : `(anomaly_map, anomaly_score)`
- **anomaly_map** : Array numpy (518, 518) avec score par pixel
- **anomaly_score** : Score global de l'image (plus élevé = plus anormal)

### `test_single_image(image_path)`
- **Returns** : Dictionnaire avec résultats complets
- **Génère** : Visualisations automatiques (original, heatmap, overlay)

## ⚡ Performances

| Méthode | Temps initialisation | Temps par image | Total pour 100 images |
|---------|---------------------|-----------------|----------------------|
| **MuSc Original** | - | ~10-30s | ~30+ minutes |
| **MuSc Efficient** | ~30-60s | ~0.1-0.5s | ~1-2 minutes |

## 🔧 Configuration

```python
tester = MuScEfficientTester(
    reference_folder="./references",
    model_name='ViT-L-14-336',        # Modèle backbone
    pretrained='openai',               # Pré-entraînement
    image_size=518,                    # Taille d'image
    feature_layers=[5, 11, 17, 23],   # Couches de features
    r_list=[1, 3, 5],                 # Degrés d'agrégation LNAMD
    device=0                          # GPU (0, 1, ...) ou -1 pour CPU
)
```

### Modèles disponibles
- **CLIP** : `ViT-B-32`, `ViT-B-16`, `ViT-L-14`, `ViT-L-14-336` (recommandé)
- **DINO** : `dino_vitbase8`, `dino_vitbase16`, `dinov2_vitb14`, `dinov2_vitl14`

## 💡 Conseils d'utilisation

1. **Images de référence** : 
   - Utilisez des images "normales" représentatives
   - Plus vous en avez (10-100+), mieux c'est
   - Elles doivent être du même domaine que vos tests

2. **Optimisation mémoire** :
   - Réduisez `image_size` si problème de mémoire
   - Utilisez moins de `feature_layers`
   - Réduisez `r_list` à `[3]` seulement

3. **Interprétation** :
   - Score > 0.5 : probablement anormal
   - Score > 1.0 : très anormal
   - Les scores dépendent de vos images de référence

## 🆘 Résolution de problèmes

### Erreur mémoire GPU
```python
# Solution 1: Réduire la taille
tester = MuScEfficientTester(image_size=224, ...)

# Solution 2: Utiliser CPU
tester = MuScEfficientTester(device=-1, ...)
```

### Pas assez d'images de référence
```
❌ Il faut au moins 1 image de référence
✅ Recommandé: 10-50+ images de référence
```

### Temps d'initialisation long
```
C'est normal! L'initialisation peut prendre 30s-2min selon:
- Nombre d'images de référence
- Taille du modèle
- Puissance GPU

Mais ensuite chaque test ne prend que ~0.1-0.5s!
```

## 🎯 Cas d'usage typiques

### Contrôle qualité industriel
```python
# Images de référence = produits sans défaut
# Tests = nouveaux produits à contrôler
tester = MuScEfficientTester("./produits_normaux/")

for nouveau_produit in liste_produits:
    anomaly_map, score = tester.get_anomaly_map(nouveau_produit)
    if score > seuil_defaut:
        print(f"DÉFAUT détecté dans {nouveau_produit}")
```

### Surveillance vidéo
```python
# Images de référence = scènes normales
# Tests = frames de la vidéo en temps réel
tester = MuScEfficientTester("./scenes_normales/")

for frame in video_stream:
    anomaly_map, score = tester.get_anomaly_map(frame)
    if score > seuil_alerte:
        alerte_anomalie(frame, anomaly_map)
```

---

**Cette approche est parfaite si vous voulez tester beaucoup d'images efficacement ! 🎉**
