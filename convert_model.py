"""
Script to convert the old Keras model format to a newer format
that is compatible with the current TensorFlow/Keras version.

This solves the 'batch_shape' ValueError issue.
"""
import os
import tensorflow as tf
from tensorflow.keras.models import load_model, model_from_json

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OLD_MODEL_PATH = os.path.join(BASE_DIR, 'ai_model', 'skin_disease_model.h5')
NEW_MODEL_PATH = os.path.join(BASE_DIR, 'ai_model', 'skin_disease_model_new.h5')

def convert_model():
    """
    Convert the old model format to a newer format.
    """
    print("Starting model conversion...")
    print(f"Loading old model from: {OLD_MODEL_PATH}")
    
    try:
        # First, try to load the model architecture and weights separately
        # This approach often works better with legacy models
        
        # Try loading with custom objects scope (in case there are custom layers)
        try:
            model = load_model(OLD_MODEL_PATH)
            print("Model loaded successfully with standard load_model!")
        except ValueError as e:
            print(f"Standard load failed: {e}")
            print("Trying alternative method...")
            
            # Try loading with compile=False to avoid compilation issues
            model = load_model(OLD_MODEL_PATH, compile=False)
            print("Model loaded with compile=False!")
        
        # Save the model in the new format
        print(f"Saving converted model to: {NEW_MODEL_PATH}")
        model.save(NEW_MODEL_PATH)
        
        print("Model conversion successful!")
        print(f"You can now use: {NEW_MODEL_PATH}")
        
        return True
        
    except Exception as e:
        print(f"Error during conversion: {e}")
        
        # Try an alternative approach: extract architecture and weights manually
        try:
            print("\nTrying alternative approach with H5Py...")
            import h5py
            
            with h5py.File(OLD_MODEL_PATH, 'r') as f:
                # List all groups in the file
                print("H5 file structure:")
                def print_structure(name, obj):
                    print(f"  {name}: {type(obj)}")
                f.visititems(print_structure)
                
        except Exception as e2:
            print(f"H5Py approach also failed: {e2}")
        
        return False

if __name__ == "__main__":
    success = convert_model()
    if success:
        print("\n=== CONVERSION COMPLETE ===")
        print("Replace the old model file with the new one:")
        print(f"  Rename: {NEW_MODEL_PATH}")
        print(f"  To: {OLD_MODEL_PATH}")
    else:
        print("\n=== CONVERSION FAILED ===")
        print("Please check the model file or consider retraining the model.")
