"""
Script to fix the legacy model by extracting architecture and weights,
then saving in a new format compatible with current Keras.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import h5py
import json

MODEL_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases\skindiseasesdetector\skindiseasesdetector\ai_model\skin_disease_model (4).h5'
OUTPUT_PATH = MODEL_PATH.replace('.h5', '_fixed_v2.h5')

def explore_h5_structure():
    """Explore the H5 file structure to understand how to fix it."""
    print("=== Exploring H5 File Structure ===")
    
    with h5py.File(MODEL_PATH, 'r') as f:
        def print_structure(name, obj):
            indent = "  " * name.count('/')
            if isinstance(obj, h5py.Group):
                print(f"{indent}[GROUP] {name}")
            else:
                print(f"{indent}[DATASET] {name}: {obj.shape}")
        
        f.visititems(print_structure)
        
        # Check for model config
        if 'model_config' in f.attrs:
            print("\n=== Model Config ===")
            config_str = f.attrs['model_config']
            if isinstance(config_str, bytes):
                config_str = config_str.decode('utf-8')
            print(config_str[:1000])  # Print first 1000 chars
        
        # Check for Keras version
        if 'keras_version' in f.attrs:
            print("\n=== Keras Version ===")
            print(f"Keras version: {f.attrs['keras_version']}")
        
        if 'backend' in f.attrs:
            print(f"Backend: {f.attrs['backend']}")

def extract_and_save_model():
    """Try to extract model config and save a new model."""
    print("\n=== Attempting to Extract and Fix Model ===")
    
    try:
        # Try loading with legacy approach
        import tensorflow.compat.v1 as tf1
        tf1.disable_v2_behavior()
        
        print("Trying with tf1.keras...")
        model = tf1.keras.models.load_model(MODEL_PATH)
        
        print("Model loaded! Saving in new format...")
        model.save(OUTPUT_PATH)
        print(f"Model saved to: {OUTPUT_PATH}")
        return True
        
    except Exception as e:
        print(f"tf1 approach failed: {e}")
    
    try:
        # Try using the model_config directly
        with h5py.File(MODEL_PATH, 'r') as f:
            if 'model_config' in f.attrs:
                config_str = f.attrs['model_config']
                if isinstance(config_str, bytes):
                    config_str = config_str.decode('utf-8')
                
                # Parse the config
                import json
                config = json.loads(config_str)
                
                print(f"Model config found: {config.get('class_name', 'Unknown')}")
                
                # Try to create model from config
                from tensorflow.keras.models import model_from_config
                model = model_from_config(config)
                
                # Try to load weights
                print("Loading weights...")
                model.load_weights(MODEL_PATH)
                
                print("Model reconstructed! Saving in new format...")
                model.save(OUTPUT_PATH)
                print(f"Model saved to: {OUTPUT_PATH}")
                return True
                
    except Exception as e:
        print(f"model_from_config approach failed: {e}")
    
    return False

def manual_fix():
    """Manually fix by reading H5 and modifying the model_config."""
    print("\n=== Manual Fix Approach ===")
    
    # Read the H5 file and create a new one without batch_shape
    import h5py
    
    output_temp = OUTPUT_PATH.replace('.h5', '_temp.h5')
    
    with h5py.File(MODEL_PATH, 'r') as f_in:
        with h5py.File(output_temp, 'w') as f_out:
            # Copy all attributes
            for attr_name in f_in.attrs:
                f_out.attrs[attr_name] = f_in.attrs[attr_name]
            
            # Copy all datasets and groups
            def copy_recursive(src, dst):
                for key in src.keys():
                    if isinstance(src[key], h5py.Group):
                        dst.create_group(key)
                        copy_recursive(src[key], dst[key])
                    else:
                        dst.create_dataset(key, data=src[key])
            
            copy_recursive(f_in, f_out)
    
    print(f"Created temp copy at: {output_temp}")
    
    # Now try to load and save properly
    try:
        import tensorflow.compat.v1 as tf1
        tf1.disable_v2_behavior()
        
        # This might work now
        model = tf1.keras.models.load_model(output_temp)
        model.save(OUTPUT_PATH)
        
        print(f"Model saved to: {OUTPUT_PATH}")
        
        # Clean up temp file
        os.remove(output_temp)
        return True
    except Exception as e:
        print(f"Manual fix failed: {e}")
        
        # Try a different approach - modify the model_config in the h5
        try:
            import json
            
            with h5py.File(MODEL_PATH, 'r+') as f:
                if 'model_config' in f.attrs:
                    config_str = f.attrs['model_config']
                    if isinstance(config_str, bytes):
                        config_str = config_str.decode('utf-8')
                    
                    config = json.loads(config_str)
                    
                    # Fix the input layer config
                    if 'config' in config:
                        if 'layers' in config['config']:
                            for layer in config['config']['layers']:
                                if 'config' in layer and 'batch_input_shape' in layer['config']:
                                    # Replace batch_input_shape with batch_shape
                                    layer['config']['batch_shape'] = layer['config'].pop('batch_input_shape')
                    
                    # Save modified config
                    new_config_str = json.dumps(config)
                    f.attrs['model_config'] = new_config_str
                    
                    print("Modified batch_input_shape to batch_shape in model_config")
                    
                    # Try loading now
                    import tensorflow.compat.v1 as tf1
                    tf1.disable_v2_behavior()
                    model = tf1.keras.models.load_model(MODEL_PATH)
                    model.save(OUTPUT_PATH)
                    
                    print(f"Model saved to: {OUTPUT_PATH}")
                    return True
                    
        except Exception as e2:
            print(f"Modified config approach also failed: {e2}")
    
    return False

if __name__ == "__main__":
    # First explore the structure
    explore_h5_structure()
    
    # Try to fix the model
    success = extract_and_save_model()
    
    if not success:
        success = manual_fix()
    
    if success:
        print("\n=== SUCCESS ===")
        print(f"Fixed model saved to: {OUTPUT_PATH}")
        print("\nNow update views.py to use this new model!")
    else:
        print("\n=== FAILED ===")
        print("Could not fix the model automatically.")
        print("You may need to retrain the model with the current Keras version.")

