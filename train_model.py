"""
Training script for skin disease classification using MobileNetV2.
This script fine-tunes a pre-trained model on the skin disease dataset.
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('WARNING')

# Paths
DATASET_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases/skindiseasesdetector/IMG_CLASSES'
MODEL_OUTPUT_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases/skindiseasesdetector/skindiseasesdetector/ai_model/skin_disease_mobilenet.h5'

# Image parameters
IMG_SIZE = 224
BATCH_SIZE = 32

# Class names mapping (folder names -> readable names)
CLASS_MAPPING = {
    '1. Eczema 1677': 'Eczema',
    '2. Melanoma 15.75k': 'Melanoma',
    '3. Atopic Dermatitis - 1.25k': 'Atopic Dermatitis',
    '4. Basal Cell Carcinoma (BCC) 3323': 'Basal Cell Carcinoma',
    '5. Melanocytic Nevi (NV) - 7970': 'Melanocytic Nevi',
    '6. Benign Keratosis-like Lesions (BKL) 2624': 'Benign Keratosis',
    '7. Psoriasis pictures Lichen Planus and related diseases - 2k': 'Psoriasis',
    '8. Seborrheic Keratoses and other Benign Tumors - 1.8k': 'Seborrheic Keratoses',
    '9. Tinea Ringworm Candidiasis and other Fungal Infections - 1.7k': 'Tinea Ringworm',
    '10. Warts Molluscum and other Viral Infections - 2103': 'Warts'
}

# Ordered class names (same order as folders)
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

def create_data_generators():
    """Create training and validation data generators with data augmentation."""
    
    # Training data generator with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        fill_mode='nearest',
        validation_split=0.2  # 20% for validation
    )
    
    # Validation data generator (only rescaling)
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    val_generator = val_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    # Print class indices
    print("\n=== Class Mapping ===")
    for class_name, idx in train_generator.class_indices.items():
        print(f"  {idx}: {CLASS_MAPPING.get(class_name, class_name)}")
    
    return train_generator, val_generator


def create_model(num_classes):
    """Create MobileNetV2-based model with custom classification head."""
    
    # Load pre-trained MobileNetV2 (exclude top layers)
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    
    # Output layer - 10 classes for skin diseases
    outputs = Dense(num_classes, activation='softmax', name='output')(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    
    return model


def train_model():
    """Main training function."""
    
    print("=" * 60)
    print("SKIN DISEASE CLASSIFIER TRAINING")
    print("=" * 60)
    
    # Create data generators
    print("\nLoading dataset...")
    train_generator, val_generator = create_data_generators()
    
    num_classes = len(train_generator.class_indices)
    print(f"\nNumber of classes: {num_classes}")
    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    
    # Create model
    print("\nCreating model...")
    model = create_model(num_classes)
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            MODEL_OUTPUT_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Training - Phase 1: Train only the classification head
    print("\n" + "=" * 60)
    print("PHASE 1: Training classification head (frozen base)")
    print("=" * 60)
    
    history = model.fit(
        train_generator,
        epochs=10,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Phase 2: Fine-tune the model (unfreeze top layers of base model)
    print("\n" + "=" * 60)
    print("PHASE 2: Fine-tuning (unfreezing base model)")
    print("=" * 60)
    
    # Unfreeze the top 30 layers of the base model
    base_model = model.layers[0]
    for layer in base_model.layers[-30:]:
        layer.trainable = True
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Continue training
    history = model.fit(
        train_generator,
        epochs=15,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    print(f"\nSaving model to: {MODEL_OUTPUT_PATH}")
    model.save(MODEL_OUTPUT_PATH)
    
    # Print training results
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Best validation accuracy: {max(history.history['val_accuracy']) * 100:.2f}%")
    print(f"Model saved to: {MODEL_OUTPUT_PATH}")
    
    # Save class mapping
    class_indices = train_generator.class_indices
    print("\n=== Final Class Mapping ===")
    for folder_name, idx in class_indices.items():
        print(f"  {idx}: {CLASS_MAPPING.get(folder_name, folder_name)}")
    
    return model, history


if __name__ == "__main__":
    train_model()

