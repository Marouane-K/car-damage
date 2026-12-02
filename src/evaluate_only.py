"""
Script d'évaluation rapide - charge les modèles entraînés et génère les résultats
"""
import sys
sys.path.append('.')

import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from preprocessing import create_data_generators

def plot_confusion_matrix(model, model_name, test_gen, y_true):
    """Génère et sauvegarde la matrice de confusion"""
    y_pred_prob = model.predict(test_gen, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Intact', 'Endommagé'],
                yticklabels=['Intact', 'Endommagé'])
    plt.title(f'Matrice de Confusion - {model_name}')
    plt.ylabel('Vérité terrain')
    plt.xlabel('Prédiction')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=150)
    plt.close()
    print("Matrice de confusion sauvegardée: results/confusion_matrix.png")

def evaluate_models(models_dict, test_gen):
    """Évalue tous les modèles sur le test set"""
    print("=== Évaluation sur le Test Set ===\n")
    
    # Obtenir les vraies labels
    y_true = test_gen.classes
    
    results = []
    best_f1 = 0
    best_model = None
    best_model_name = ""
    
    for model_name, model in models_dict.items():
        print(f"Évaluation: {model_name}")
        
        # Prédictions
        y_pred_prob = model.predict(test_gen, verbose=0)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        # Métriques
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        
        results.append({
            'Modèle': model_name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1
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

def main():
    print("Chargement des générateurs de données...")
    train_gen, val_gen, test_gen = create_data_generators()
    
    print("Chargement des modèles entraînés...")
    models_dict = {
        'CNN Simple': load_model('models/cnn_simple.keras'),
        'MobileNetV2': load_model('models/mobilenetv2.keras'),
        'ResNet50': load_model('models/resnet50.keras')
    }
    
    print("Évaluation des modèles...")
    best_model, best_name = evaluate_models(models_dict, test_gen)
    
    print(f"\n[OK] Évaluation terminée. Meilleur modèle: {best_name}")

if __name__ == "__main__":
    main()
