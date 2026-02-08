import os
import tensorflow as tf

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'best_model.keras')
TFLITE_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'model_quant.tflite')

def optimize():
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}. Please train it first.")
        return

    print("Loading model for optimization...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    print(f"Saving quantized model to {TFLITE_MODEL_PATH}...")
    with open(TFLITE_MODEL_PATH, 'wb') as f:
        f.write(tflite_model)
    
    print("Optimization complete.")

if __name__ == "__main__":
    try:
        optimize()
    except ImportError:
        print("TensorFlow not found. Skipping optimization.")
