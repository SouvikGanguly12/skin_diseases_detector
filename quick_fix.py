"""
Quick fix to restore original model and fix it correctly.
The issue is that Keras 3.x requires neither batch_shape nor shape in the model config.
"""
import os
import h5py
import json

MODEL_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases\skindiseasesdetector\skindiseasesdetector\ai_model\skin_disease_model (4).h5'

print("=== Fixing Model Config ===")

# Read the H5 file
with h5py.File(MODEL_PATH, 'r') as f:
    config_str = f.attrs['model_config']
    if isinstance(config_str, bytes):
        config_str = config_str.decode('utf-8')
    
    config = json.loads(config_str)
    
    # Remove both batch_shape and shape from InputLayer config
    for layer in config['config']['layers']:
        if layer.get('class_name') == 'InputLayer':
            if 'config' in layer:
                layer['config'].pop('batch_shape', None)
                layer['config'].pop('shape', None)
                print("Removed batch_shape and shape from InputLayer")
    
    new_config_str = json.dumps(config)

# Update the file
with h5py.File(MODEL_PATH, 'r+') as f:
    f.attrs.modify('model_config', new_config_str)

print("Done! File updated.")

