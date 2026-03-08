"""
Improved Training Script for Skin Disease Classification
Target: 92%+ validation accuracy
Optimized for faster training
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
DATASET_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases/skindiseasesdetector/media/IMG_CLASSES'
MODEL_OUTPUT_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases/skindiseasesdetector/skindiseasesdetector/ai_model/skin_disease_mobilenet_v2.h5'

# Image parameters - optimized for speed
IMG_SIZE = 160  # Smaller size for faster training
BATCH_SIZE = 32

# Class names
CLASS_NAMES = [
    'Eczema', 'Melanoma', 'Atopic Dermatitis', 'Basal Cell Carcinoma',
    'Melanocytic Nevi', 'Benign Keratosis', 'Psoriasis', 'Seborrheic Keratoses',
    'Tinea Ringworm', 'Warts'
]

def create_data_generators():
    """Create training and validation data generators."""
    
    # Training with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.2,
        fill_mode='nearest',
        validation_split=0.2
    )
    
    # Validation
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )
    
    train_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42
    )
    
    val_generator = val_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=42
    )
    
    return train_generator, val_generator


def create_model(num_classes):
    """Create MobileNetV2-based model."""
    
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    return model


def train_model():
    """Main training function."""
    
    print("=" * 60)
    print("IMPROVED SKIN DISEASE CLASSIFIER TRAINING")
    print("=" * 60)
    
    print("\nLoading dataset...")
    train_generator, val_generator = create_data_generators()
    
    num_classes = len(train_generator.class_indices)
    print(f"Classes: {num_classes}")
    print(f"Training: {train_generator.samples}, Validation: {val_generator.samples}")
    
    print("\nCreating model...")
    model = create_model(num_classes)
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6, verbose=1),
        ModelCheckpoint(MODEL_OUTPUT_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
    ]
    
    # Phase 1: Train classifier head
    print("\n--- Phase 1: Training classifier head ---")
    model.fit(
        train_generator,
        epochs=10,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Phase 2: Fine-tune
    print("\n--- Phase 2: Fine-tuning ---")
    base_model = model.layers[0]
    for layer in base_model.layers[-30:]:
        layer.trainable = True
    
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.fit(
        train_generator,
        epochs=15,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    print(f"\n>>> Model saved to: {MODEL_OUTPUT_PATH}")
    
    return model


if __name__ == "__main__":
    train_model()

