"""
Module Grad-CAM pour la localisation visuelle des dommages.
Génère une heatmap superposée à l'image originale.
"""

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Model


def make_gradcam_heatmap(img_array, model, last_conv_layer, pred_index=None):
    """
    Génère une heatmap Grad-CAM pour une image donnée.
    
    Args:
        img_array: Image prétraitée (array numpy)
        model: Modèle Keras entraîné
        last_conv_layer: Objet de la dernière couche convolutive (pas le nom)
        pred_index: Index de la classe à visualiser (None = classe prédite)
    
    Returns:
        heatmap: Carte de chaleur normalisée
    """
    # Pour MobileNetV2 et autres modèles pré-entraînés imbriqués,
    # on utilise une approche simplifiée : on crée un modèle qui va
    # de l'input principal à la couche conv ET à l'output final
    
    # Trouver le sous-modèle pré-entraîné (MobileNetV2, ResNet, etc.)
    pretrained_model = None
    for layer in model.layers:
        if 'mobilenet' in layer.name.lower() or 'resnet' in layer.name.lower() or 'vgg' in layer.name.lower():
            if hasattr(layer, 'layers'):
                pretrained_model = layer
                break
    
    if pretrained_model is None:
        # Pas de modèle pré-entraîné, essayer l'approche standard
        try:
            grad_model = Model(inputs=model.inputs, outputs=[last_conv_layer.output, model.output])
        except:
            return None
    else:
        # Pour les modèles pré-entraînés, on crée un modèle custom
        # qui prend l'input principal et sort la couche conv + output final
        try:
            # Créer un nouveau modèle Functional
            input_layer = model.inputs[0]
            
            # Passer à travers le modèle jusqu'au sous-modèle pré-entraîné
            x = input_layer
            for layer in model.layers:
                if layer == pretrained_model:
                    break
                x = layer(x)
            
            # Maintenant x est l'input du sous-modèle pré-entraîné
            # On passe à travers le sous-modèle jusqu'à la couche conv
            conv_output = None
            for layer in pretrained_model.layers:
                x = layer(x)
                if layer == last_conv_layer:
                    conv_output = x
                # Continuer jusqu'à la fin du sous-modèle
            pretrained_output = x
            
            # Passer à travers les couches restantes du modèle principal
            for layer in model.layers:
                if layer == pretrained_model:
                    continue
                if hasattr(layer, 'layers'):
                    continue  # Skip le sous-modèle déjà traité
                pretrained_output = layer(pretrained_output)
            
            # Créer le modèle grad
            grad_model = Model(inputs=input_layer, outputs=[conv_output, pretrained_output])
        except Exception as e:
            print(f"Error creating grad model: {e}")
            return None
    
    # Calculer les gradients
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    # Gradients de la classe par rapport à la feature map
    grads = tape.gradient(class_channel, last_conv_layer_output)
    
    if grads is None:
        return None
    
    # Vecteur de pondération (mean pooling des gradients)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Multiplier chaque feature map par son importance
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normaliser entre 0 et 1
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    
    return heatmap.numpy()


def get_last_conv_layer(model):
    """Trouve automatiquement l'objet de la dernière couche convolutive."""
    def find_last_conv(layers):
        for layer in reversed(layers):
            # Si c'est une couche convolutive directe
            if isinstance(layer, tf.keras.layers.Conv2D):
                return layer
            
            # Explorer les sous-modèles (Functional API et modèles pré-entraînés)
            if hasattr(layer, 'layers') and len(layer.layers) > 0:
                result = find_last_conv(layer.layers)
                if result:
                    return result
            
            # Explorer les modèles imbriqués via l'attribut model
            if hasattr(layer, 'model') and hasattr(layer.model, 'layers'):
                result = find_last_conv(layer.model.layers)
                if result:
                    return result
        
        return None
    
    # Essayer d'abord la recherche récursive
    result = find_last_conv(model.layers)
    if result:
        return result
    
    # Fallback: chercher spécifiquement dans les modèles pré-entraînés courants
    for layer in model.layers:
        if 'mobilenet' in layer.name.lower() or 'resnet' in layer.name.lower() or 'vgg' in layer.name.lower():
            if hasattr(layer, 'layers'):
                # Chercher la dernière couche conv dans ce modèle
                for sublayer in reversed(layer.layers):
                    if isinstance(sublayer, tf.keras.layers.Conv2D):
                        return sublayer
                    # Récursion dans les sous-couches
                    if hasattr(sublayer, 'layers'):
                        for subsublayer in reversed(sublayer.layers):
                            if isinstance(subsublayer, tf.keras.layers.Conv2D):
                                return subsublayer
    
    return None


def superimpose_heatmap(heatmap, original_image, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """
    Superpose la heatmap à l'image originale.
    
    Args:
        heatmap: Carte de chaleur Grad-CAM
        original_image: Image originale (array numpy, RGB)
        alpha: Transparence de la heatmap
        colormap: Colormap OpenCV à utiliser
    
    Returns:
        Image avec heatmap superposée
    """
    # Redimensionner la heatmap à la taille de l'image
    heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, colormap)
    
    # Convertir en RGB
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Superposer
    superimposed = heatmap * alpha + original_image
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)
    
    return superimposed


def preprocess_image(image_path, target_size=(224, 224)):
    """Prétraite une image pour le modèle."""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img_array = img.astype(np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array, img


def generate_gradcam_visualization(image_path, model, target_size=(224, 224)):
    """
    Pipeline complet: charge l'image, génère la heatmap et la superpose.
    
    Args:
        image_path: Chemin vers l'image
        model: Modèle Keras entraîné
        target_size: Taille cible pour le redimensionnement
    
    Returns:
        original_image: Image originale (RGB)
        superimposed_image: Image avec heatmap (RGB)
        prediction: Prédiction du modèle (0 ou 1)
        confidence: Score de confiance
    """
    # Prétraiter
    img_array, original_image = preprocess_image(image_path, target_size)
    
    # Prédiction
    pred_prob = model.predict(img_array, verbose=0)[0][0]
    prediction = int(pred_prob > 0.5)
    confidence = pred_prob if prediction == 1 else (1 - pred_prob)
    
    # Obtenir la dernière couche convolutive
    last_conv_layer = get_last_conv_layer(model)
    
    # Générer la heatmap
    if last_conv_layer:
        try:
            heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer)
            if heatmap is not None and heatmap.size > 0:
                superimposed = superimpose_heatmap(heatmap, original_image)
            else:
                print("Warning: Heatmap generation failed, returning original image")
                superimposed = original_image.copy()
        except Exception as e:
            print(f"Warning: Grad-CAM error ({e}), returning original image")
            superimposed = original_image.copy()
    else:
        print("Warning: No convolutional layer found, returning original image")
        superimposed = original_image.copy()
    
    return original_image, superimposed, prediction, confidence
