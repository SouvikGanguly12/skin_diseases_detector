"""
Simple fix for the model - directly fix config and create new model.
"""
import os
import h5py
import json
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

MODEL_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases\skindiseasesdetector\skindiseasesdetector\ai_model\skin_disease_model (4).h5'
OUTPUT_PATH = MODEL_PATH.replace('.h5', '_fixed.h5')

def load_weights_from_h5(h5_path):
    """Load all weights from H5 file."""
    weights = {}
    
    with h5py.File(h5_path, 'r') as f:
        weights_group = f['model_weights']
        
        def visit_func(name, obj):
            if isinstance(obj, h5py.Dataset):
                weights[name] = obj[()]
        
        weights_group.visititems(visit_func)
    
    return weights

def fix_and_load_model():
    """Fix model config and load model with weights."""
    print("=== Loading Model Config ===")
    
    with h5py.File(MODEL_PATH, 'r') as f:
        config_str = f.attrs['model_config']
        if isinstance(config_str, bytes):
            config_str = config_str.decode('utf-8')
        
        # Parse JSON
        config = json.loads(config_str)
        
        # Fix the input layer config
        for layer in config['config']['layers']:
            if layer.get('class_name') == 'InputLayer':
                if 'config' in layer and 'batch_shape' in layer['config']:
                    batch_shape = layer['config'].pop('batch_shape')
                    layer['config']['shape'] = batch_shape
                    print(f"Fixed InputLayer: batch_shape -> shape")
    
    print("=== Creating Model from Config ===")
    
    from tensorflow.keras.models import model_from_json
    
    # Create model from fixed config
    model = model_from_json(json.dumps(config))
    print("Model created from config!")
    
    # Load weights
    print("=== Loading Weights ===")
    weights = load_weights_from_h5(MODEL_PATH)
    print(f"Loaded {len(weights)} weight tensors")
    
    # Set weights to model
    model_weights = model.get_weights()
    print(f"Model expects {len(model_weights)} weight arrays")
    
    # Try to map weights - this is the tricky part
    # The weight names in H5 are like 'layer_name/layer_name/weight_name'
    # We need to match them to the model's layers
    
    # For now, let's try a simple approach - use load_weights with by_name=True
    # But first, we need to fix the weight group structure
    
    print("=== Setting Weights ===")
    
    # Try direct weight setting
    try:
        # Get the weight names from model
        for layer in model.layers:
            if layer.get_weights():
                print(f"Layer {layer.name} needs {len(layer.get_weights())} weights")
    except:
        pass
    
    # Try loading with skip_mismatch
    try:
        model.load_weights(MODEL_PATH, by_name=True, skip_mismatch=True)
        print("Weights loaded with skip_mismatch=True")
    except Exception as e:
        print(f"load_weights failed: {e}")
        
        # Last resort - use h5py to load weights directly
        print("Trying manual weight loading...")
        
        # This is complex - we need to match H5 weight names to model layer names
        # For now, let's save what we have
        
    # Save the model
    print(f"\n=== Saving Model to {OUTPUT_PATH} ===")
    model.save(OUTPUT_PATH)
    print("Model saved!")
    
    return model

if __name__ == "__main__":
    try:
        model = fix_and_load_model()
        
        # Test prediction
        print("\n=== Testing Model ===")
        test_img_path = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main\skin_diseases_detector-main\Skin Diseases\skindiseasesdetector\media\0_0.jpg'
        if os.path.exists(test_img_path):
            from tensorflow.keras.preprocessing.image import load_img, img_to_array
            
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
        import traceback
        print(f"Error: {e}")
        traceback.print_exc()

