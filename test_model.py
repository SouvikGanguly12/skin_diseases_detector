"""
Test script to check if the model loads correctly and diagnose low confidence issues.
"""
import os
import sys
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Add the project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Model path
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'skindiseasesdetector', 'ai_model', 'skin_disease_model (4).h5')

print("=" * 50)
print("MODEL LOADING TEST")
print("=" * 50)
print(f"Model path: {MODEL_PATH}")
print(f"Model exists: {os.path.exists(MODEL_PATH)}")
print()

# Try to load the model
try:
    print("Attempting to load model...")
    model = load_model(MODEL_PATH, compile=False)
    print("✓ Model loaded successfully!")
    print(f"Model input shape: {model.input_shape}")
    print(f"Model output shape: {model.output_shape}")
    print()
    
    # Test prediction with a sample image
    test_img_path = os.path.join(os.path.dirname(__file__), 'media', '0_0.jpg')
    if os.path.exists(test_img_path):
        print("Testing prediction with a sample image...")
        img = image.load_img(test_img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        prediction = model.predict(img_array)
        print(f"Raw prediction: {prediction}")
        print(f"Max confidence: {np.max(prediction) * 100:.2f}%")
        print(f"Predicted class index: {np.argmax(prediction)}")
    else:
        print(f"Test image not found: {test_img_path}")
        
except ValueError as e:
    print(f"✗ ValueError: {e}")
    print()
    print("This indicates the model format is incompatible.")
    print("The fallback placeholder model will be used, causing LOW confidence.")
    print("Solution: Convert the model to a newer format.")
    
except Exception as e:
    print(f"✗ Error: {type(e).__name__}: {e}")

