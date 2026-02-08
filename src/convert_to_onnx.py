import os
import tensorflow as tf
import tf2onnx
import onnx

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
KERAS_MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.keras')
ONNX_MODEL_PATH = os.path.join(MODEL_DIR, 'model.onnx')

def convert():
    if not os.path.exists(KERAS_MODEL_PATH):
        print(f"Error: Keras model not found at {KERAS_MODEL_PATH}")
        return

    print(f"Loading Keras model from {KERAS_MODEL_PATH}...")
    model = tf.keras.models.load_model(KERAS_MODEL_PATH)
    
    spec = (tf.TensorSpec((None, 96, 96, 1), tf.float32, name="input"),)
    
    print(f"Converting to ONNX...")
    model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
    
    print(f"Saving ONNX model to {ONNX_MODEL_PATH}...")
    with open(ONNX_MODEL_PATH, "wb") as f:
        f.write(model_proto.SerializeToString())
        
    print("Conversion complete.")

if __name__ == "__main__":
    convert()
