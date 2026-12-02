"""
Module de prétraitement des données pour la classification des dommages de véhicules.
Extraction, analyse de distribution, split train/val/test et data augmentation.
"""

import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2

# Configuration
DATA_DIR = 'data1a'
TRAIN_DIR = os.path.join(DATA_DIR, 'training')
VAL_DIR = os.path.join(DATA_DIR, 'validation')
PROCESSED_DIR = 'processed_data'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Classes
CLASSES = ['00-damage', '01-whole']
CLASS_NAMES = ['Endommagé', 'Intact']


def analyze_dataset():
    """Analyse la distribution des classes et génère un graphique."""
    print("=== Analyse du dataset ===")
    
    train_damage = len(os.listdir(os.path.join(TRAIN_DIR, '00-damage')))
    train_whole = len(os.listdir(os.path.join(TRAIN_DIR, '01-whole')))
    val_damage = len(os.listdir(os.path.join(VAL_DIR, '00-damage')))
    val_whole = len(os.listdir(os.path.join(VAL_DIR, '01-whole')))
    
    print(f"Training - Damage: {train_damage}, Whole: {train_whole}")
    print(f"Validation - Damage: {val_damage}, Whole: {val_whole}")
    print(f"Total images: {train_damage + train_whole + val_damage + val_whole}")
    
    # Graphique de distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Training
    ax1.bar(['Endommagé', 'Intact'], [train_damage, train_whole], color=['#e74c3c', '#2ecc71'])
    ax1.set_title('Distribution - Training Set')
    ax1.set_ylabel('Nombre d\'images')
    
    # Validation
    ax2.bar(['Endommagé', 'Intact'], [val_damage, val_whole], color=['#e74c3c', '#2ecc71'])
    ax2.set_title('Distribution - Validation Set')
    ax2.set_ylabel('Nombre d\'images')
    
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/class_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Graphique sauvegardé: results/class_distribution.png")


def split_train_val():
    """
    Split training en train (85%) et validation (15%).
    Le dossier validation/ original devient le test set.
    """
    print("\n=== Split Train/Val/Test ===")
    
    # Créer les dossiers
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    for split in ['train', 'val', 'test']:
        for cls in CLASSES:
            os.makedirs(os.path.join(PROCESSED_DIR, split, cls), exist_ok=True)
    
    # Test set = validation original
    for cls in CLASSES:
        src_dir = os.path.join(VAL_DIR, cls)
        dst_dir = os.path.join(PROCESSED_DIR, 'test', cls)
        for img in os.listdir(src_dir):
            shutil.copy(os.path.join(src_dir, img), os.path.join(dst_dir, img))
    
    # Split training original en train/val
    for cls in CLASSES:
        src_dir = os.path.join(TRAIN_DIR, cls)
        images = os.listdir(src_dir)
        
        train_imgs, val_imgs = train_test_split(
            images, test_size=0.15, random_state=42, stratify=[cls] * len(images)
        )
        
        for img in train_imgs:
            shutil.copy(os.path.join(src_dir, img), os.path.join(PROCESSED_DIR, 'train', cls, img))
        for img in val_imgs:
            shutil.copy(os.path.join(src_dir, img), os.path.join(PROCESSED_DIR, 'val', cls, img))
    
    # Afficher les stats
    for split in ['train', 'val', 'test']:
        damage = len(os.listdir(os.path.join(PROCESSED_DIR, split, '00-damage')))
        whole = len(os.listdir(os.path.join(PROCESSED_DIR, split, '01-whole')))
        print(f"{split.upper()}: Damage={damage}, Whole={whole}, Total={damage+whole}")


def create_data_generators():
    """Crée les générateurs de données avec data augmentation pour le train."""
    print("\n=== Création des Data Generators ===")
    
    # Data augmentation pour le training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        fill_mode='nearest'
    )
    
    # Normalisation simple pour val et test
    val_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        os.path.join(PROCESSED_DIR, 'train'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=CLASSES,
        shuffle=True
    )
    
    val_generator = val_datagen.flow_from_directory(
        os.path.join(PROCESSED_DIR, 'val'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=CLASSES,
        shuffle=False
    )
    
    test_generator = test_datagen.flow_from_directory(
        os.path.join(PROCESSED_DIR, 'test'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=CLASSES,
        shuffle=False
    )
    
    print(f"Train samples: {train_generator.samples}")
    print(f"Val samples: {val_generator.samples}")
    print(f"Test samples: {test_generator.samples}")
    
    return train_generator, val_generator, test_generator


if __name__ == '__main__':
    analyze_dataset()
    split_train_val()
    train_gen, val_gen, test_gen = create_data_generators()
    print("\n[OK] Pretraitement termine avec succes")
