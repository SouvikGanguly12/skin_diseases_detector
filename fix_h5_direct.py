"""
Simplest possible fix - just fix the H5 file in place.
"""
import os
import h5py
import json

MODEL_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases\skindiseasesdetector\skindiseasesdetector\ai_model\skin_disease_model (4).h5'

# Read the H5 file
print("Reading H5 file...")
with h5py.File(MODEL_PATH, 'r') as f:
    # Get model config
    config_str = f.attrs['model_config']
    if isinstance(config_str, bytes):
        config_str = config_str.decode('utf-8')
    
    # Parse JSON
    config = json.loads(config_str)
    
    # Fix the input layer config
    fixed = False
    for layer in config['config']['layers']:
        if layer.get('class_name') == 'InputLayer':
            if 'config' in layer and 'batch_shape' in layer['config']:
                batch_shape = layer['config'].pop('batch_shape')
                layer['config']['shape'] = list(batch_shape)
                print(f"Fixed: batch_shape {batch_shape} -> shape {layer['config']['shape']}")
                fixed = True
    
    if not fixed:
        print("No batch_shape found to fix!")
    
    # Save fixed config
    new_config_str = json.dumps(config)

# Now update the file directly
print("Updating H5 file...")
with h5py.File(MODEL_PATH, 'r+') as f:
    f.attrs.modify('model_config', new_config_str)

print("Done! File updated.")
print("\nTrying to load the model...")

# Try to load
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from tensorflow.keras.models import load_model

try:
    model = load_model(MODEL_PATH, compile=False)
    print("SUCCESS! Model loaded!")
except Exception as e:
    print(f"Failed: {e}")

