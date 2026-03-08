"""
Test script to verify the trained model works correctly with different images.
"""
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Paths
MODEL_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases/skindiseasesdetector/skindiseasesdetector/ai_model/skin_disease_mobilenet.h5'
MEDIA_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases\skindiseasesdetector\media'

# Class names (must match training order)
CLASS_NAMES = [
    'Eczema',
    'Melanoma', 
    'Atopic Dermatitis',
    'Basal Cell Carcinoma',
    'Melanocytic Nevi',
    'Benign Keratosis',
    'Psoriasis',
    'Seborrheic Keratoses',
    'Tinea Ringworm',
    'Warts'
]

def test_model():
    """Test the trained model with multiple images."""
    
    print("=" * 60)
    print("TESTING TRAINED MODEL")
    print("=" * 60)
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"\n❌ ERROR: Model not found at: {MODEL_PATH}")
        print("\nPlease run the training script first:")
        print("  python train_model.py")
        return
    
    print(f"\n✓ Model found at: {MODEL_PATH}")
    
    # Load model
    print("Loading model...")
    try:
        model = load_model(MODEL_PATH, compile=False)
        print("✓ Model loaded successfully!")
        print(f"  Input shape: {model.input_shape}")
        print(f"  Output shape: {model.output_shape}")
    except Exception as e:
        print(f"❌ ERROR loading model: {e}")
        return
    
    # Get list of test images
    if os.path.exists(MEDIA_PATH):
        image_files = [f for f in os.listdir(MEDIA_PATH) if f.endswith(('.jpg', '.jpeg', '.png'))]
    else:
        image_files = []
    
    if not image_files:
        print("\n⚠ No test images found in media folder!")
        print("Using a simple test with random data...")
        
        # Create a simple test with random data
        test_img = np.random.rand(224, 224, 3) * 255
        test_img = np.expand_dims(test_img, axis=0) / 255.0
        predictions = model.predict(test_img, verbose=0)
    else:
        print(f"\nTesting with {len(image_files)} images...")
        
        for img_file in image_files[:5]:  # Test first 5 images
            img_path = os.path.join(MEDIA_PATH, img_file)
            print(f"\n--- Testing: {img_file} ---")
            
            try:
                # Load and preprocess image
                img = image.load_img(img_path, target_size=(224, 224))
                img_array = image.img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0) / 255.0
                
                # Make prediction
                predictions = model.predict(img_array, verbose=0)
                
                # Get results
                predicted_class = CLASS_NAMES[np.argmax(predictions)]
                confidence = np.max(predictions) * 100
                
                print(f"  Prediction: {predicted_class}")
                print(f"  Confidence: {confidence:.2f}%")
                
                # Show top 3 predictions
                top_3_idx = np.argsort(predictions[0])[-3:][::-1]
                print(f"  Top 3 predictions:")
                for idx in top_3_idx:
                    print(f"    - {CLASS_NAMES[idx]}: {predictions[0][idx] * 100:.2f}%")
                    
            except Exception as e:
                print(f"  ❌ Error processing image: {e}")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)
    
    # Summary
    print("\nModel Output Summary:")
    print(f"  Number of classes: {len(CLASS_NAMES)}")
    print("  Classes:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {i}: {name}")


if __name__ == "__main__":
    test_model()

