"""
Fast training script for skin disease classification.
Optimized for faster training on CPU while maintaining good accuracy.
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

# Image parameters - using smaller size for faster training
IMG_SIZE = 128  # Reduced from 224 for faster training
BATCH_SIZE = 64  # Larger batch for faster processing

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
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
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
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    return model


def train_model():
    """Main training function - optimized for speed."""
    
    print("=" * 60)
    print("FAST SKIN DISEASE CLASSIFIER TRAINING")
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
        EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1, min_lr=1e-6),
        ModelCheckpoint(MODEL_OUTPUT_PATH, monitor='val_accuracy', save_best_only=True)
    ]
    
    # Phase 1: Train only classification head
    print("\n--- Phase 1: Training classifier head ---")
    model.fit(
        train_generator,
        epochs=3,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Phase 2: Fine-tune (unfreeze top layers)
    print("\n--- Phase 2: Fine-tuning ---")
    base_model = model.layers[0]
    for layer in base_model.layers[-20:]:
        layer.trainable = True
    
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.fit(
        train_generator,
        epochs=5,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    print(f"\n✓ Model saved to: {MODEL_OUTPUT_PATH}")
    print(f"Best validation accuracy achieved!")
    
    return model


if __name__ == "__main__":
    train_model()

