"""
Application Streamlit pour la détection et classification des dommages de véhicules.
Interface moderne avec visualisation Grad-CAM.
"""

import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
import os
import sys

# Ajouter le dossier src au path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from gradcam import generate_gradcam_visualization

# Configuration
st.set_page_config(
    page_title="Détection de Dommages Véhicules",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS pour un design moderne
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1e3a8a;
        text-align: center;
        margin-bottom: 2rem;
        padding: 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .sub-header {
        font-size: 1.3rem;
        color: #4b5563;
        margin-bottom: 1rem;
        text-align: center;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .damage-badge {
        background-color: #ef4444;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
    }
    .intact-badge {
        background-color: #10b981;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
    }
    .footer {
        text-align: center;
        padding: 2rem;
        margin-top: 3rem;
        background-color: #f3f4f6;
        border-radius: 10px;
    }
    .footer h3 {
        color: #1e3a8a;
        margin-bottom: 1rem;
    }
    .footer-links {
        display: flex;
        justify-content: center;
        gap: 2rem;
        flex-wrap: wrap;
    }
    .footer-link {
        color: #4b5563;
        text-decoration: none;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        transition: background-color 0.3s;
    }
    .footer-link:hover {
        background-color: #e5e7eb;
    }
    .team-info {
        margin-top: 1rem;
        color: #6b7280;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# Chargement du modèle
@st.cache_resource
def load_model():
    """Charge le meilleur modèle entraîné."""
    model_path = 'models/best_vehicle_damage_model.keras'
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path)
        return model
    else:
        st.error("Modèle non trouvé. Veuillez d'abord entraîner le modèle avec python src/train.py")
        return None


def main():
    # Header
    st.markdown('<h1 class="main-header">🚗 Système de Détection de Dommages Véhicules</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Classification par CNN avec localisation visuelle Grad-CAM</p>', unsafe_allow_html=True)
    
    # Charger le modèle
    model = load_model()
    if model is None:
        st.stop()
    
    # Sidebar
    st.sidebar.title("Options")
    st.sidebar.info("""
    Cette application utilise un réseau de neurones convolutif (CNN) pour détecter si un véhicule est endommagé ou intact.
    
    **Architecture:** Transfer Learning (MobileNetV2 / ResNet50)
    **Technique:** Grad-CAM pour la localisation visuelle
    """)
    
    # Zone de téléchargement
    st.markdown("### 📤 Télécharger une image")
    
    # Images d'exemple intégrées
    example_col1, example_col2, example_col3 = st.columns(3)
    
    with example_col1:
        if st.button("🚗 Exemple 1", use_container_width=True):
            example_path = "examples/example_damage_1.jpg"
            if os.path.exists(example_path):
                st.session_state.uploaded_file = example_path
    
    with example_col2:
        if st.button("🚙 Exemple 2", use_container_width=True):
            example_path = "examples/example_intact_1.jpg"
            if os.path.exists(example_path):
                st.session_state.uploaded_file = example_path
    
    with example_col3:
        if st.button("🚕 Exemple 3", use_container_width=True):
            example_path = "examples/example_damage_2.jpg"
            if os.path.exists(example_path):
                st.session_state.uploaded_file = example_path
    
    # Upload ou utilisation de l'exemple
    uploaded_file = st.file_uploader(
        "Ou choisissez un fichier (JPG, JPEG, PNG)",
        type=['jpg', 'jpeg', 'png']
    )
    
    # Déterminer le chemin de l'image à traiter
    image_path = None
    if uploaded_file is not None:
        # Sauvegarder temporairement le fichier uploadé
        temp_path = "temp_upload.jpg"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        image_path = temp_path
    elif 'uploaded_file' in st.session_state:
        image_path = st.session_state.uploaded_file
    
    # Traitement si une image est disponible
    if image_path and os.path.exists(image_path):
        st.markdown("---")
        
        # Générer la visualisation Grad-CAM
        with st.spinner("Analyse en cours..."):
            try:
                original, superimposed, prediction, confidence = generate_gradcam_visualization(
                    image_path, model, target_size=(224, 224)
                )
                
                # Afficher les résultats
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### 📷 Image Originale")
                    st.image(original, use_column_width=True)
                
                with col2:
                    st.markdown("#### 🔥 Localisation (Grad-CAM)")
                    st.image(superimposed, use_column_width=True)
                
                # Diagnostic
                st.markdown("---")
                st.markdown("### 📊 Diagnostic")
                
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                
                with metric_col1:
                    if prediction == 0:
                        st.markdown('<div class="damage-badge">Véhicule Endommagé</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="intact-badge">Véhicule Intact</div>', unsafe_allow_html=True)
                
                with metric_col2:
                    st.metric("Confiance", f"{confidence * 100:.2f}%")
                
                with metric_col3:
                    prob_damage = 1 - confidence if prediction == 1 else confidence
                    prob_intact = confidence if prediction == 1 else 1 - confidence
                    st.metric("Probabilité Endommagé", f"{prob_damage * 100:.2f}%")
                
                # Graphique des probabilités
                st.markdown("---")
                st.markdown("### 📈 Probabilités par Classe")
                
                fig, ax = plt.subplots(figsize=(8, 4))
                classes = ['Endommagé', 'Intact']
                probs = [prob_damage, prob_intact]
                colors = ['#ef4444', '#10b981']
                
                bars = ax.bar(classes, probs, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
                ax.set_ylabel('Probabilité')
                ax.set_ylim([0, 1])
                ax.set_title('Distribution des probabilités', fontweight='bold')
                
                # Ajouter les valeurs sur les barres
                for bar, prob in zip(bars, probs):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{prob*100:.1f}%',
                           ha='center', va='bottom', fontweight='bold')
                
                ax.grid(True, alpha=0.3, axis='y')
                plt.tight_layout()
                st.pyplot(fig)
                
                # Nettoyer le fichier temporaire si c'était un upload
                if uploaded_file is not None and os.path.exists(temp_path):
                    os.remove(temp_path)
                    
            except Exception as e:
                st.error(f"Erreur lors du traitement: {str(e)}")
                st.error("Assurez-vous que l'image est valide et que le modèle est correctement entraîné.")
    
    else:
        st.info("👆 Téléchargez une image ou cliquez sur un exemple pour commencer l'analyse.")
        
        # Afficher des instructions
        with st.expander("ℹ️ Comment utiliser l'application"):
            st.markdown("""
            1. **Télécharger une image**: Cliquez sur "Browse files" pour sélectionner une image de véhicule (JPG, JPEG, PNG)
            2. **Ou utiliser un exemple**: Cliquez sur l'un des boutons d'exemple pour tester avec des images du dataset
            3. **Visualisation**: L'application affichera:
               - L'image originale à gauche
               - La heatmap Grad-CAM à droite (zones rouges = zones importantes pour la décision)
               - Le diagnostic (Endommagé / Intact)
               - Le score de confiance
               - Un graphique des probabilités
            
            **Interprétation de la heatmap:**
            - Les zones en rouge/orange indiquent les régions que le modèle a utilisées pour sa décision
            - Pour les véhicules endommagés, la heatmap devrait se concentrer sur la zone du dommage
            """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div class="footer">
        <h3>🚗 Système de Détection de Dommages Véhicules</h3>
        <div class="footer-links">
            <a href="https://linkedin.com/in/marouane-krir" target="_blank" class="footer-link">👤 Marouane KRIR - LinkedIn</a>
            <a href="https://github.com/Marouane-K" target="_blank" class="footer-link">💻 Marouane KRIR - GitHub</a>
            <a href="https://linkedin.com/in/hamza-el-bahjaoui" target="_blank" class="footer-link">👤 Hamza EL BAHJAOUI - LinkedIn</a>
            <a href="https://github.com/hamza-elbahjaoui" target="_blank" class="footer-link">💻 Hamza EL BAHJAOUI - GitHub</a>
        </div>
        <div class="team-info">
            <p>🎓 École Marocaine des Sciences de l'Ingénieur (EMSI) | 5 DDSI 2</p>
            <p>📚 Module: Deep Learning | Année: 2024-2025</p>
        </div>
    </div>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()
