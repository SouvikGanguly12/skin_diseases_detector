"""
Fix the model config to remove DTypePolicy references.
This converts Keras 3 dtype config to simple strings.
"""
import os
import h5py
import json

MODEL_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases\skindiseasesdetector\skindiseasesdetector\ai_model\skin_disease_model (4).h5'

print("=== Fixing DTypePolicy in Model Config ===")

def fix_dtype(obj):
    """Recursively replace DTypePolicy dicts with simple dtype strings."""
    if isinstance(obj, dict):
        if obj.get('class_name') == 'DTypePolicy':
            # Get the dtype name from config
            return obj.get('config', {}).get('name', 'float32')
        # Process all keys in the dict
        return {k: fix_dtype(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [fix_dtype(item) for item in obj]
    return obj

# Read the H5 file
with h5py.File(MODEL_PATH, 'r') as f:
    config_str = f.attrs['model_config']
    if isinstance(config_str, bytes):
        config_str = config_str.decode('utf-8')
    
    config = json.loads(config_str)
    
    # Fix the config
    config = fix_dtype(config)
    
    new_config_str = json.dumps(config)

# Update the file
with h5py.File(MODEL_PATH, 'r+') as f:
    f.attrs.modify('model_config', new_config_str)

print("Done! DTypePolicy references replaced with simple dtype strings.")

# Test loading
print("\n=== Testing Model Load ===")
import tensorflow as tf
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("Model loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

