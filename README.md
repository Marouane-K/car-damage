# 🚗 Système de Détection et Classification des Dommages sur les Véhicules

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)

Projet académique de Deep Learning en Computer Vision utilisant des CNN et Transfer Learning pour détecter si un véhicule est endommagé ou intact.

## 📋 Description du projet

Ce système utilise des réseaux de neurones convolutifs (CNN) pour classifier des images de véhicules en deux catégories :
- **Endommagé** (00-damage)
- **Intact** (01-whole)

L'application inclut une visualisation Grad-CAM pour localiser visuellement les zones de dommage détectées par le modèle, offrant ainsi une explicabilité des prédictions du réseau de neurones.

## 👥 Équipe

Ce projet a été réalisé dans le cadre du module **Deep Learning** à l'**École Marocaine des Sciences de l'Ingénieur (EMSI)**.

- **Marouane KRIR** - [@LinkedIn](https://linkedin.com/in/marouane-krir) | [@GitHub](https://github.com/Marouane-K)
- **Hamza EL BAHJAOUI** - [@LinkedIn](https://linkedin.com/in/hamza-el-bahjaoui) | [@GitHub](https://github.com/hamza-elbahjaoui)

**Classe** : 5 DDSI 2 (Développement Digital et Systèmes d'Information)
**Année** : 2024-2025

## 🏗️ Architecture

### Approche technique
- **Classification par CNN** (pas de détection d'objets type YOLO)
- **Transfer Learning** avec MobileNetV2 et ResNet50
- **Grad-CAM** pour l'explicabilité visuelle
- **Data Augmentation** (rotation, zoom, flip, shift)

### Modèles comparés
1. **CNN Simple** - Architecture construite de zéro (Conv2D + MaxPooling + Dropout + Dense)
2. **MobileNetV2** - Transfer Learning avec base gelée
3. **ResNet50** - Transfer Learning avec base gelée

## 📊 Dataset

- **Source**: `data1a/` (extrait de `archive.zip`)
- **Structure**:
  - `training/00-damage/` - 920 images de véhicules endommagés
  - `training/01-whole/` - 920 images de véhicules intacts
  - `validation/00-damage/` - 230 images (test set)
  - `validation/01-whole/` - 230 images (test set)
- **Split final**:
  - Train: 1564 images (85% du training original)
  - Validation: 276 images (15% du training original)
  - Test: 460 images (validation original)

## 🚀 Installation

```bash
# Installer les dépendances
pip install -r requirements.txt
```

## 💻 Utilisation

### 1. Prétraitement des données

```bash
python src/preprocessing.py
```

Cette commande:
- Extrait et analyse la distribution des classes
- Crée le split train/val/test
- Génère `results/class_distribution.png`

### 2. Entraînement des modèles

```bash
python src/train.py
```

Cette commande:
- Entraîne les 3 modèles sur 12 époques
- Applique EarlyStopping et ReduceLROnPlateau
- Sauvegarde les modèles dans `models/`
- Génère les courbes d'apprentissage dans `results/learning_curves.png`
- Crée le tableau comparatif `results/models_comparison.md`
- Génère la matrice de confusion `results/confusion_matrix.png`
- Sauvegarde le meilleur modèle sous `models/best_vehicle_damage_model.keras`

### 3. Lancer l'application web

```bash
streamlit run app.py
```

L'application permet de:
- Uploader une image de véhicule
- Visualiser l'image originale et la heatmap Grad-CAM
- Obtenir le diagnostic (Endommagé/Intact) avec score de confiance
- Voir le graphique des probabilités par classe
- Tester avec 3 images d'exemple intégrées

## 📁 Structure du projet

```
car-damage/
├── data1a/                    # Dataset original
│   ├── training/
│   │   ├── 00-damage/
│   │   └── 01-whole/
│   └── validation/
│       ├── 00-damage/
│       └── 01-whole/
├── processed_data/            # Données prétraitées (train/val/test)
├── src/
│   ├── preprocessing.py       # Prétraitement et data augmentation
│   ├── train.py               # Entraînement des 3 modèles
│   └── gradcam.py             # Implémentation Grad-CAM
├── notebooks/
│   └── training_experiments.ipynb  # Notebook d'expérimentations
├── models/
│   ├── cnn_simple.keras
│   ├── mobilenetv2.keras
│   ├── resnet50.keras
│   └── best_vehicle_damage_model.keras
├── results/
│   ├── class_distribution.png
│   ├── learning_curves.png
│   ├── confusion_matrix.png
│   ├── models_comparison.csv
│   └── models_comparison.md
├── app.py                     # Application Streamlit
├── requirements.txt           # Dépendances Python
└── README.md                  # Ce fichier
```

## 📈 Résultats

Après entraînement sur le dataset, les performances des 3 modèles sur le jeu de test sont :

| Modèle | Accuracy | Precision | Recall | F1-Score |
|--------|----------|-----------|--------|----------|
| CNN Simple | 80.87% | 81.25% | 79.35% | 80.27% |
| **MobileNetV2** | **88.91%** | **92.59%** | **86.84%** | **89.57%** |
| ResNet50 | 60.43% | 59.86% | 61.76% | 53.57% |

**Meilleur modèle** : MobileNetV2 (F1-Score: 89.57%)

Les résultats détaillés sont disponibles dans `results/models_comparison.md` après entraînement.

Métriques évaluées:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC/AUC

## 🌐 Déploiement

L'application peut être déployée sur **Streamlit Cloud** :

1. Créer un dépôt GitHub avec ce projet
2. Connecter le compte sur [share.streamlit.io](https://share.streamlit.io)
3. Sélectionner le dépôt et le fichier `app.py`
4. L'application sera automatiquement déployée

**Note** : Assurez-vous que le fichier `models/best_vehicle_damage_model.keras` est inclus dans le dépôt Git.

## 🔧 Configuration

- **Taille des images**: 224x224 pixels
- **Batch size**: 32
- **Époques**: 12 (avec EarlyStopping)
- **Learning rate**: 0.001 (avec réduction automatique)
- **Optimiseur**: Adam
- **Loss**: Binary Crossentropy

## 📝 Technologies utilisées

- **Python 3.8+**
- **TensorFlow/Keras** - Deep Learning
- **OpenCV** - Traitement d'images
- **Scikit-learn** - Métriques d'évaluation
- **Matplotlib/Seaborn** - Visualisation
- **Streamlit** - Interface web
- **Pandas** - Manipulation de données

## 👨‍💻 Auteurs
- **Marouane KRIR** - [@LinkedIn](https://linkedin.com/in/marouane-krir) | [@GitHub](https://github.com/Marouane-K)
- **Hamza EL BAHJAOUI** - [@LinkedIn](https://linkedin.com/in/hamza-el-bahjaoui) | [@GitHub](https://github.com/hamza-elbahjaoui)

Projet académique - Sujet 14: Système de détection et de classification des dommages sur les véhicules
