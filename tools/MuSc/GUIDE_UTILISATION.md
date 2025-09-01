# 🎯 MuSc - Test sur Images Personnalisées

Voici les fichiers créés pour vous permettre de tester MuSc sur vos propres images :

## 📁 Fichiers créés

1. **`test_custom_images.py`** - Script principal pour tester sur images personnalisées
2. **`test_custom_example.sh`** - Script bash automatique (recommandé)
3. **`simple_test_example.py`** - Exemple simple avec interface guidée
4. **`check_dependencies.py`** - Vérification des dépendances
5. **`configs/custom_test.yaml`** - Configuration d'exemple
6. **`README_CUSTOM.md`** - Documentation complète

## 🚀 Utilisation rapide

### Option 1 : Script automatique (le plus simple)
```bash
# 1. Créer un dossier avec vos images (minimum 2 images)
mkdir test_images
cp /chemin/vers/vos/images/* test_images/

# 2. Lancer le test
./test_custom_example.sh test_images
```

### Option 2 : Exemple guidé
```bash
# Interface simple avec instructions
python simple_test_example.py
```

### Option 3 : Script Python direct
```bash
python test_custom_images.py --folder ./test_images
```

## ⚡ Vérification avant utilisation

```bash
# Vérifier que tout est prêt
python check_dependencies.py
```

## 📊 Ce que vous obtiendrez

- **Scores d'anomalie** pour chaque image (0 = normal, plus élevé = anormal)
- **Cartes de chaleur** montrant les zones anormales
- **Visualisations** avec superposition originale + anomalies
- **Classement** des images par score d'anomalie

## 🎯 Principe de fonctionnement

MuSc utilise le **Mutual Scoring** : chaque image est comparée à toutes les autres images du jeu de test. Une image qui diffère beaucoup des autres sera considérée comme anormale.

C'est pourquoi il faut **au minimum 2 images**, et idéalement **10-50 images** pour de meilleurs résultats.

## 🔧 Personnalisation

Modifiez les paramètres dans le script selon vos besoins :

- **Modèle** : `ViT-L-14-336` (par défaut), `ViT-B-32`, `dinov2_vitl14`, etc.
- **Taille d'image** : `518` (par défaut), `224`, `384`, etc.
- **Batch size** : `4` (par défaut), réduire si problème de mémoire
- **Device** : `0` (premier GPU), `-1` (CPU)

## 💡 Conseils

1. **Images cohérentes** : Utilisez des images du même domaine/type
2. **Variabilité** : Plus vous avez d'images variées, mieux c'est
3. **Résolution** : Les images sont automatiquement redimensionnées
4. **Formats** : JPG, PNG, BMP, TIFF supportés

## 🆘 En cas de problème

1. Vérifiez les dépendances : `python check_dependencies.py`
2. Réduisez le batch size si erreur mémoire
3. Assurez-vous d'avoir au moins 2 images
4. Consultez `README_CUSTOM.md` pour plus de détails

---

**Bon test avec MuSc ! 🎉**
