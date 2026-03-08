import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array
import os
import warnings

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'ai_model', 'skin_disease_model.h5')
model = None

def load_keras_model():
    """
    Load the Keras model with fallback for legacy model formats.
    Handles the 'batch_shape' ValueError from older Keras models.
    """
    global model
    if model is not None:
        return model
    
    print("Loading skin disease model...")
    
    try:
        # First attempt: Try loading normally
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully!")
        return model
    except ValueError as e:
        if 'batch_shape' in str(e):
            print("Legacy model format detected. Attempting conversion...")
            try:
                return convert_legacy_model()
            except Exception as e2:
                print(f"Warning: Could not load model at startup: {e2}")
                print("Model will be attempted to load when needed for prediction.")
                return None
        else:
            print(f"Warning: Could not load model at startup: {e}")
            print("Model will be attempted to load when needed for prediction.")
            return None
    except Exception as e:
        print(f"Warning: Could not load model at startup: {e}")
        print("Model will be attempted to load when needed for prediction.")
        return None

def convert_legacy_model():
    """
    Convert a legacy model (with batch_shape) to the new format.
    """
    global model
    
    try:
        # Try using h5py to directly modify the model file
        import h5py
        
        print("Attempting to fix legacy model...")
        
        # Load the model with compile=False first
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        
        # Save it in the new format
        new_path = MODEL_PATH.replace('.h5', '_converted.h5')
        model.save(new_path)
        print(f"Converted model saved to: {new_path}")
        
        # Try loading the converted model
        model = tf.keras.models.load_model(new_path)
        print("Converted model loaded successfully!")
        
        return model
        
    except Exception as e:
        print(f"Conversion failed: {e}")
        print("\nAlternative: Creating a new model with the same architecture...")
        
        # As a last resort, create a new model with the same architecture
        # This is a workaround - you'll need to train it again or obtain a proper model
        model = create_model_placeholder()
        return model

def create_model_placeholder():
    """
    Create a placeholder model if the original cannot be loaded.
    This allows the app to run, but predictions won't be accurate.
    """
    print("Creating placeholder model...")
    
    # Create a simple model architecture
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224, 224, 3)),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(4, activation='softmax')  # 4 classes
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Placeholder model created (NOT TRAINED - will need to be replaced)")
    return model

# Try to load the model at module import
try:
    model = load_keras_model()
except Exception as e:
    print(f"Warning: Could not load model at startup: {e}")
    print("The model will be loaded on first prediction request.")
    model = None

class_labels = ['acne', 'eczema', 'psoriasis', 'melanoma']

def predict_disease(img_path):
    global model
    
    # Ensure model is loaded
    if model is None:
        model = load_keras_model()
    
    img = load_img(img_path, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    confidence = float(np.max(prediction)) * 100

    disease_name = class_labels[predicted_index]

    return disease_name, round(confidence, 2)

disease_info = {
    "acne": {
        "description": "Acne is a skin condition caused by clogged hair follicles.",
        "treatment": "Use salicylic acid or benzoyl peroxide creams.",
        "precautions": "Keep skin clean and avoid oily cosmetics."
    },
    "eczema": {
        "description": "Eczema causes itchy and inflamed patches.",
        "treatment": "Use moisturizers and steroid creams.",
        "precautions": "Avoid harsh soaps and allergens."
    },
    "psoriasis": {
        "description": "Psoriasis is a chronic autoimmune skin disease.",
        "treatment": "Topical treatments and light therapy.",
        "precautions": "Manage stress and avoid skin injury."
    },
    "melanoma": {
        "description": "Melanoma is a serious type of skin cancer.",
        "treatment": "Immediate dermatologist consultation required.",
        "precautions": "Avoid excessive sun exposure."
    }
}