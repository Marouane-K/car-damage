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
    page_title="CarGuard Vision",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS pour un design automobile professionnel
st.markdown("""
<style>
    /* Global styles */
    .stApp {
        background-color: #f8f9fa;
    }
    
    /* Header styles */
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        color: #1a1a2e;
        text-align: center;
        margin-bottom: 0.5rem;
        padding: 1.5rem;
        border-bottom: 3px solid #e74c3c;
        letter-spacing: -0.5px;
    }
    
    .sub-header {
        font-size: 1.2rem;
        color: #6c757d;
        margin-bottom: 2rem;
        text-align: center;
        font-weight: 400;
    }
    
    /* Card styles */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 8px;
        color: #1a1a2e;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        border: 1px solid #e9ecef;
    }
    
    /* Badge styles */
    .damage-badge {
        background-color: #e74c3c;
        color: white;
        padding: 0.8rem 1.8rem;
        border-radius: 6px;
        font-weight: 600;
        font-size: 1.1rem;
        text-align: center;
        border: none;
    }
    
    .intact-badge {
        background-color: #27ae60;
        color: white;
        padding: 0.8rem 1.8rem;
        border-radius: 6px;
        font-weight: 600;
        font-size: 1.1rem;
        text-align: center;
        border: none;
    }
    
    /* Button styles */
    .stButton > button {
        background-color: #1a1a2e;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 0.6rem 1.5rem;
        font-weight: 500;
        font-size: 0.95rem;
        transition: background-color 0.2s ease;
    }
    
    .stButton > button:hover {
        background-color: #2d2d44;
    }
    
    /* File uploader styles */
    .stFileUploader {
        border: 2px dashed #ced4da;
        border-radius: 8px;
        padding: 2rem;
        background: white;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    
    /* Metric styles */
    [data-testid="stMetricValue"] {
        color: #1a1a2e;
        font-size: 1.8rem;
        font-weight: 600;
    }
    
    /* Footer styles */
    .footer {
        text-align: center;
        padding: 2rem;
        margin-top: 3rem;
        background-color: #f8f9fa;
        border-radius: 8px;
        color: #1a1a2e;
        border-top: 3px solid #e74c3c;
    }
    
    .footer h3 {
        color: #1a1a2e;
        margin-bottom: 1.2rem;
        font-size: 1.4rem;
        font-weight: 600;
    }
    
    .footer-links {
        display: flex;
        justify-content: center;
        gap: 1rem;
        flex-wrap: wrap;
        margin-bottom: 1rem;
    }
    
    .footer-link {
        color: #1a1a2e;
        text-decoration: none;
        padding: 0.5rem 1rem;
        border-radius: 4px;
        background: #e9ecef;
        transition: background-color 0.2s ease;
        font-size: 0.9rem;
    }
    
    .footer-link:hover {
        background: #dee2e6;
        color: #1a1a2e;
    }
    
    .team-info {
        margin-top: 1rem;
        color: #6c757d;
        font-size: 0.85rem;
        line-height: 1.6;
    }
    
    /* Section headers */
    h3 {
        color: #1a1a2e;
        font-weight: 600;
        margin-top: 1.5rem;
        margin-bottom: 0.8rem;
        font-size: 1.3rem;
    }
    
    /* Info box */
    .stInfo {
        background-color: #e3f2fd;
        border-left: 4px solid #1976d2;
        border-radius: 4px;
        padding: 1rem;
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
    st.markdown('<h1 class="main-header">🚗 CarGuard Vision</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Système de Détection et Classification des Dommages sur les Véhicules</p>', unsafe_allow_html=True)
    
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
        <h3>🚗 CarGuard Vision</h3>
        <div class="footer-links">
            <a href="https://linkedin.com/in/marouane-krir" target="_blank" class="footer-link">Marouane KRIR - LinkedIn</a>
            <a href="https://github.com/Marouane-K" target="_blank" class="footer-link">Marouane KRIR - GitHub</a>
            <a href="https://linkedin.com/in/hamza-el-bahjaoui" target="_blank" class="footer-link">Hamza EL BAHJAOUI - LinkedIn</a>
            <a href="https://github.com/HamzaElbahjaoui" target="_blank" class="footer-link">Hamza EL BAHJAOUI - GitHub</a>
        </div>
        <div class="team-info">
            <p>École Marocaine des Sciences de l'Ingénieur (EMSI) | 5 DDSI 2</p>
            <p>Module: Deep Learning | Année: 2026-2027</p>
        </div>
    </div>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()
