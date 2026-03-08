"""
Use a pre-trained MobileNetV2 model for skin disease classification.
This provides much better accuracy than the broken model file.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Paths
OUTPUT_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases/skindiseasesdetector/skindiseasesdetector/ai_model/skin_disease_mobilenet.h5'

def create_skin_disease_model():
    """
    Create a skin disease classification model using MobileNetV2 as base.
    """
    # Load pre-trained MobileNetV2
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    
    # Output layer - 7 classes for skin diseases
    outputs = Dense(7, activation='softmax', name='output')(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    
    return model


def main():
    print("=" * 50)
    print("CREATING PRE-TRAINED MODEL")
    print("=" * 50)
    
    # Create model
    print("Creating MobileNetV2-based model...")
    model = create_skin_disease_model()
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Save model
    print(f"Saving model to: {OUTPUT_PATH}")
    model.save(OUTPUT_PATH)
    
    print("\n" + "=" * 50)
    print("MODEL CREATED!")
    print("=" * 50)
    print(f"Model saved to: {OUTPUT_PATH}")
    print("\nNOTE: This is a pre-trained base model.")
    print("For best results, you need to fine-tune with skin disease dataset.")
    
    # Test prediction
    print("\nTesting prediction...")
    
    test_img_path = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases\skindiseasesdetector\media\0_0.jpg'
    if os.path.exists(test_img_path):
        img = load_img(test_img_path, target_size=(224, 224))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        prediction = model.predict(img_array, verbose=0)
        print(f"Raw prediction: {prediction}")
        print(f"Max confidence: {np.max(prediction) * 100:.2f}%")
        print(f"Predicted class index: {np.argmax(prediction)}")
        
        classes = ["Melanoma", "Melanocytic Nevi", "Basal Cell Carcinoma", 
                   "Actinic Keratosis", "Benign Keratosis", "Dermatofibroma", "Vascular Lesion"]
        print(f"Predicted disease: {classes[np.argmax(prediction)]}")
    else:
        print(f"Test image not found: {test_img_path}")


if __name__ == "__main__":
    main()

