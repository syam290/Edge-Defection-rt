import os
import cv2
import numpy as np
import tensorflow as tf
import argparse

CLASSES = ['Normal', 'Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Random', 'Scratch', 'Near-full']

def load_and_prep_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image at {image_path}")
    img = cv2.resize(img, (96, 96))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=-1) # Add channel dim
    img = np.expand_dims(img, axis=0)  # Add batch dim
    return img

def predict(image_path, model_path):
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    print(f"Processing image {image_path}...")
    img = load_and_prep_image(image_path)
    
    print("Predicting...")
    preds = model.predict(img)
    class_idx = np.argmax(preds)
    confidence = np.max(preds)
    
    print(f"Prediction: {CLASSES[class_idx]} ({confidence*100:.2f}%)")
    return CLASSES[class_idx], confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run inference on a wafer map image')
    parser.add_argument('image_path', type=str, help='Path to the image file')
    parser.add_argument('--model', type=str, default='models/best_model.keras', help='Path to the trained model')
    
    args = parser.parse_args()
    
    # Adjust model path if relative
    if not os.path.isabs(args.model):
        base_dir = os.path.dirname(os.path.dirname(__file__))
        args.model = os.path.join(base_dir, args.model)
        
    predict(args.image_path, args.model)
