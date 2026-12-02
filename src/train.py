"""
Module d'entraînement des modèles CNN pour la classification des dommages de véhicules.
Compare 3 architectures: CNN simple, MobileNetV2, ResNet50.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, 
    GlobalAveragePooling2D, Input
)
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import pandas as pd
import seaborn as sns

# Configuration
PROCESSED_DIR = 'processed_data'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 12
CLASSES = ['00-damage', '01-whole']
CLASS_NAMES = ['Endommagé', 'Intact']
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)


def get_data_generators():
    """Crée les générateurs de données."""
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
    
    val_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    train_gen = train_datagen.flow_from_directory(
        os.path.join(PROCESSED_DIR, 'train'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=CLASSES,
        shuffle=True
    )
    
    val_gen = val_datagen.flow_from_directory(
        os.path.join(PROCESSED_DIR, 'val'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=CLASSES,
        shuffle=False
    )
    
    test_gen = test_datagen.flow_from_directory(
        os.path.join(PROCESSED_DIR, 'test'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=CLASSES,
        shuffle=False
    )
    
    return train_gen, val_gen, test_gen


def build_simple_cnn():
    """Modèle 1: CNN simple construit de zéro."""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dropout(0.5),
        Dense(512, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model, "CNN Simple"


def build_mobilenetv2():
    """Modèle 2: Transfer Learning avec MobileNetV2."""
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False
    
    inputs = Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model, "MobileNetV2"


def build_resnet50():
    """Modèle 3: Transfer Learning avec ResNet50."""
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False
    
    inputs = Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model, "ResNet50"


def train_model(model, model_name, train_gen, val_gen):
    """Entraîne un modèle avec callbacks."""
    print(f"\n{'='*50}")
    print(f"Entraînement: {model_name}")
    print(f"{'='*50}")
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
    ]
    
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    # Sauvegarder le modèle
    model_path = f"models/{model_name.lower().replace(' ', '_')}.keras"
    model.save(model_path)
    print(f"Modèle sauvegardé: {model_path}")
    
    return history, model_path


def plot_learning_curves(histories):
    """Génère les courbes d'apprentissage pour les 3 modèles."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    model_names = list(histories.keys())
    
    for idx, (name, history) in enumerate(histories.items()):
        # Accuracy
        axes[0, idx].plot(history.history['accuracy'], label='Train', linewidth=2)
        axes[0, idx].plot(history.history['val_accuracy'], label='Val', linewidth=2)
        axes[0, idx].set_title(f'{name} - Accuracy', fontsize=12, fontweight='bold')
        axes[0, idx].set_ylabel('Accuracy')
        axes[0, idx].legend()
        axes[0, idx].grid(True, alpha=0.3)
        
        # Loss
        axes[1, idx].plot(history.history['loss'], label='Train', linewidth=2)
        axes[1, idx].plot(history.history['val_loss'], label='Val', linewidth=2)
        axes[1, idx].set_title(f'{name} - Loss', fontsize=12, fontweight='bold')
        axes[1, idx].set_ylabel('Loss')
        axes[1, idx].set_xlabel('Epoch')
        axes[1, idx].legend()
        axes[1, idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/learning_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Courbes d'apprentissage sauvegardées: results/learning_curves.png")


def evaluate_models(models_dict, test_gen):
    """Évalue tous les modèles sur le test set et génère un comparatif."""
    print("\n=== Évaluation sur le Test Set ===")
    
    results = []
    best_model = None
    best_f1 = 0
    best_model_name = ""
    
    # Obtenir les vraies labels
    y_true = test_gen.classes
    
    for model_name, model in models_dict.items():
        print(f"\nÉvaluation: {model_name}")
        
        # Prédictions
        y_pred_prob = model.predict(test_gen, verbose=0)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        # Métriques
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_pred_prob)
        
        results.append({
            'Modèle': model_name,
            'Accuracy': f"{accuracy:.4f}",
            'Precision': f"{precision:.4f}",
            'Recall': f"{recall:.4f}",
            'F1-Score': f"{f1:.4f}",
            'ROC/AUC': f"{auc:.4f}"
        })
        
        # Garder le meilleur modèle (F1-Score)
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = model_name
        
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  F1-Score: {f1:.4f}")
    
    # Créer le tableau comparatif
    df = pd.DataFrame(results)
    df.to_csv('results/models_comparison.csv', index=False)
    
    # Créer version Markdown (sans tabulate)
    markdown_table = "# Comparaison des Modèles\n\n"
    markdown_table += "| Modèle | Accuracy | Precision | Recall | F1-Score |\n"
    markdown_table += "|--------|----------|-----------|--------|----------|\n"
    for _, row in df.iterrows():
        markdown_table += f"| {row['Modèle']} | {row['Accuracy']:.4f} | {row['Precision']:.4f} | {row['Recall']:.4f} | {row['F1-Score']:.4f} |\n"
    markdown_table += f"\n**Meilleur modèle: {best_model_name}** (F1-Score: {best_f1:.4f})"
    
    with open('results/models_comparison.md', 'w', encoding='utf-8') as f:
        f.write(markdown_table)
    
    print("\nTableau comparatif sauvegardé: results/models_comparison.md")
    
    # Matrice de confusion du meilleur modèle
    plot_confusion_matrix(best_model, best_model_name, test_gen, y_true)
    
    # Sauvegarder le meilleur modèle
    best_model.save('models/best_vehicle_damage_model.keras')
    print(f"Meilleur modèle sauvegardé: models/best_vehicle_damage_model.keras")
    
    return best_model, best_model_name


def plot_confusion_matrix(model, model_name, test_gen, y_true):
    """Génère et sauvegarde la matrice de confusion."""
    y_pred_prob = model.predict(test_gen, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f'Matrice de Confusion - {model_name}', fontsize=14, fontweight='bold')
    plt.ylabel('Vraie classe')
    plt.xlabel('Classe prédite')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Matrice de confusion sauvegardée: results/confusion_matrix.png")


def main():
    """Pipeline principal d'entraînement."""
    print("="*60)
    print("SYSTÈME DE CLASSIFICATION DES DOMMAGES DE VÉHICULES")
    print("="*60)
    
    # Charger les données
    train_gen, val_gen, test_gen = get_data_generators()
    
    # Définir les modèles
    models_to_train = [
        build_simple_cnn(),
        build_mobilenetv2(),
        build_resnet50()
    ]
    
    # Entraîner tous les modèles
    histories = {}
    trained_models = {}
    
    for model, name in models_to_train:
        history, model_path = train_model(model, name, train_gen, val_gen)
        histories[name] = history
        # Recharger le modèle pour évaluation
        trained_models[name] = tf.keras.models.load_model(model_path)
    
    # Générer les courbes d'apprentissage
    plot_learning_curves(histories)
    
    # Évaluer et comparer
    best_model, best_name = evaluate_models(trained_models, test_gen)
    
    print("\n" + "="*60)
    print("✓ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS")
    print(f"✓ Meilleur modèle: {best_name}")
    print("="*60)


if __name__ == '__main__':
    main()
