"""
Remove 'synchronized' keyword from model config.
"""
import h5py
import json
import re

MODEL_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases\skindiseasesdetector\skindiseasesdetector\ai_model\skin_disease_model (4).h5'

print("=== Fixing 'synchronized' in Model Config ===")

# Read the H5 file
with h5py.File(MODEL_PATH, 'r') as f:
    config_str = f.attrs['model_config']
    if isinstance(config_str, bytes):
        config_str = config_str.decode('utf-8')

# Remove synchronized keyword from the config
# First convert to JSON to process
config = json.loads(config_str)

# Remove any 'synchronized' keys from layer configs
def remove_sync(obj):
    if isinstance(obj, dict):
        obj.pop('synchronized', None)
        return {k: remove_sync(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [remove_sync(item) for item in obj]
    return obj

config = remove_sync(config)
new_config_str = json.dumps(config)

# Update the file
with h5py.File(MODEL_PATH, 'r+') as f:
    f.attrs.modify('model_config', new_config_str)

print("Done! 'synchronized' keyword removed.")

# Test
print("\n=== Testing ===")
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from tensorflow.keras.models import load_model
model = load_model(MODEL_PATH, compile=False)
print("SUCCESS! Model loaded!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

