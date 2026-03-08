"""
Direct fix for the model by modifying the H5 file's model_config.
Changes 'batch_shape' to 'shape' in the model config.
"""
import os
import h5py
import json

MODEL_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases\skindiseasesdetector\skindiseasesdetector\ai_model\skin_disease_model (4).h5'
OUTPUT_PATH = MODEL_PATH.replace('.h5', '_converted.h5')

def fix_model_config():
    """Fix the model config in the H5 file by replacing batch_shape with shape."""
    print("=== Fixing Model Config ===")
    
    # Read the H5 file
    with h5py.File(MODEL_PATH, 'r') as f:
        # Get the model config
        config_str = f.attrs['model_config']
        if isinstance(config_str, bytes):
            config_str = config_str.decode('utf-8')
        
        print(f"Original config (first 500 chars): {config_str[:500]}")
        
        # Parse JSON
        config = json.loads(config_str)
        
        # Fix the input layer config - change batch_shape to shape
        if 'config' in config and 'layers' in config['config']:
            for layer in config['config']['layers']:
                if layer.get('class_name') == 'InputLayer':
                    if 'config' in layer and 'batch_shape' in layer['config']:
                        # Convert batch_shape to shape (remove the None first dimension)
                        batch_shape = layer['config'].pop('batch_shape')
                        # Create shape from batch_shape, replacing None with None (keep as is for shape)
                        layer['config']['shape'] = batch_shape
                        print(f"Fixed InputLayer: batch_shape {batch_shape} -> shape {layer['config']['shape']}")
        
        # Save the modified config
        new_config_str = json.dumps(config)
        
        print(f"\nNew config (first 500 chars): {new_config_str[:500]}")
        
    # Write the fixed config to a new H5 file
    print(f"\nCreating new model file: {OUTPUT_PATH}")
    
    # Copy the entire file and replace the config
    with h5py.File(MODEL_PATH, 'r') as f_in:
        with h5py.File(OUTPUT_PATH, 'w') as f_out:
            # Copy all groups and datasets
            f_in.copy(f_out, '.')
            
            # Override the model_config attribute
            f_out.attrs['model_config'] = new_config_str
    
    print(f"Model saved to: {OUTPUT_PATH}")
    return OUTPUT_PATH

if __name__ == "__main__":
    output_path = fix_model_config()
    
    # Try loading the fixed model
    print("\n=== Testing Fixed Model ===")
    try:
        from tensorflow.keras.models import load_model
        model = load_model(output_path, compile=False)
        print("SUCCESS! Model loaded successfully!")
        
        # Test prediction
        import numpy as np
        from tensorflow.keras.preprocessing.image import load_img, img_to_array
        
        test_img_path = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-mainkindiseasesdetector\media\/Skin Diseases\s0_0.jpg'
        if os.path.exists(test_img_path):
            img = load_img(test_img_path, target_size=(224, 224))
            img_array = img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0
            
            prediction = model.predict(img_array, verbose=0)
            print(f"Raw prediction: {prediction}")
            print(f"Max confidence: {np.max(prediction) * 100:.2f}%")
            print(f"Predicted class index: {np.argmax(prediction)}")
            
            classes = ["Eczema", "Melanoma", "Atopic Dermatitis", "Basal Cell Carcinoma", 
                       "Melanocytic Nevi", "Benign Keratosis", "Psoriasis", "Seborrheic Keratoses",
                       "Tinea Ringworm", "Warts"]
            print(f"Predicted disease: {classes[np.argmax(prediction)]}")
        else:
            print(f"Test image not found: {test_img_path}")
            
    except Exception as e:
        print(f"Failed to load fixed model: {e}")

