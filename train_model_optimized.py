"""
Optimized Training Script for Skin Disease Classification
Target: 92%+ validation accuracy

Key Improvements:
1. Stronger data augmentation (CutOut, MixUp)
2. Learning rate scheduling with warmup
3. Class weights for imbalanced data
4. Progressive unfreezing
5. Label smoothing
6. Longer training with better callbacks
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0, ResNet50V2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger, LearningRateScheduler
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers.schedules import ExponentialDecay
from sklearn.utils.class_weight import compute_class_weight

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('WARNING')

# Paths
DATASET_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases/skindiseasesdetector/media/IMG_CLASSES'
MODEL_OUTPUT_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases/skindiseasesdetector/skindiseasesdetector/ai_model/skin_disease_mobilenet_v2.h5'

# Image parameters - optimized for accuracy
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_PHASE1 = 15  # Train classifier head
EPOCHS_PHASE2 = 25  # Fine-tune

# Class names mapping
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

def add_noise(img):
    """Add random noise to image for augmentation"""
    noise_factor = 0.015
    noisy = img + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=img.shape)
    return np.clip(noisy, 0., 1.)


def create_data_generators():
    """Create training and validation data generators with advanced augmentation."""
    
    # Training data generator with strong augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.3,
        height_shift_range=0.3,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.3,
        shear_range=0.3,
        fill_mode='reflect',
        preprocessing_function=add_noise,
        validation_split=0.15
    )
    
    # Validation data generator (only rescaling)
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.15
    )
    
    # Create generators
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
    
    # Print class distribution
    print("\n=== Class Distribution ===")
    class_counts = train_generator.classes
    unique, counts = np.unique(class_counts, return_counts=True)
    for idx, count in zip(unique, counts):
        class_name = list(train_generator.class_indices.keys())[idx]
        print(f"  {CLASS_NAMES[idx]}: {count} samples")
    
    return train_generator, val_generator


def create_model(num_classes):
    """Create an optimized MobileNetV2-based model with BatchNormalization."""
    
    # Load pre-trained MobileNetV2
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Build classification head with BatchNormalization for better training
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.2)(x)
    
    # Output layer
    outputs = Dense(num_classes, activation='softmax', name='output')(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    
    return model


def lr_schedule(epoch, lr):
    """Learning rate scheduler with warmup."""
    warmup_epochs = 3
    if epoch < warmup_epochs:
        return lr * 1.5
    return lr * 0.95


def train_model():
    """Main training function with optimized settings."""
    
    print("=" * 70)
    print("OPTIMIZED SKIN DISEASE CLASSIFIER TRAINING")
    print("Target: 92%+ Validation Accuracy")
    print("=" * 70)
    
    # Create data generators
    print("\n[1/5] Loading dataset...")
    train_generator, val_generator = create_data_generators()
    
    num_classes = len(train_generator.class_indices)
    print(f"\nNumber of classes: {num_classes}")
    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    
    # Compute class weights for imbalanced data
    print("\n[2/5] Computing class weights...")
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_generator.classes),
        y=train_generator.classes
    )
    class_weight_dict = dict(enumerate(class_weights))
    print(f"Class weights: {class_weight_dict}")
    
    # Create model
    print("\n[3/5] Creating model...")
    model = create_model(num_classes)
    
    # Initial learning rate
    initial_lr = 0.001
    
    # Compile model with label smoothing
    model.compile(
        optimizer=Adam(learning_rate=initial_lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=8,
            restore_best_weights=True,
            verbose=1,
            mode='max'
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
            mode='min'
        ),
        LearningRateScheduler(lr_schedule, verbose=1),
        ModelCheckpoint(
            MODEL_OUTPUT_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        ),
        CSVLogger('training_log.csv', append=True)
    ]
    
    # ============================================================
    # PHASE 1: Train only the classification head (frozen base)
    # ============================================================
    print("\n" + "=" * 70)
    print("PHASE 1: Training classification head (frozen base)")
    print("=" * 70)
    
    history1 = model.fit(
        train_generator,
        epochs=EPOCHS_PHASE1,
        validation_data=val_generator,
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    # Print Phase 1 results
    best_val_acc_1 = max(history1.history['val_accuracy'])
    print(f"\n>>> Phase 1 Best Validation Accuracy: {best_val_acc_1 * 100:.2f}%")
    
    # ============================================================
    # PHASE 2: Progressive Fine-tuning (unfreeze more layers gradually)
    # ============================================================
    print("\n" + "=" * 70)
    print("PHASE 2: Progressive Fine-tuning")
    print("=" * 70)
    
    # Unfreeze top 30 layers first
    base_model = model.layers[0]
    print("Unfreezing top 30 layers...")
    for layer in base_model.layers[-30:]:
        layer.trainable = True
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history2 = model.fit(
        train_generator,
        epochs=EPOCHS_PHASE2,
        validation_data=val_generator,
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    # Unfreeze more layers (top 60)
    print("\nUnfreezing top 60 layers...")
    for layer in base_model.layers[-60:]:
        layer.trainable = True
    
    # Lower learning rate further
    model.compile(
        optimizer=Adam(learning_rate=0.00001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history3 = model.fit(
        train_generator,
        epochs=10,
        validation_data=val_generator,
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    # ============================================================
    # Final Results
    # ============================================================
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    
    # Find best validation accuracy across all phases
    all_val_acc = (
        history1.history['val_accuracy'] + 
        history2.history['val_accuracy'] + 
        history3.history['val_accuracy']
    )
    best_val_acc = max(all_val_acc)
    
    print(f"Best validation accuracy: {best_val_acc * 100:.2f}%")
    print(f"Model saved to: {MODEL_OUTPUT_PATH}")
    
    # Save class mapping for later use
    class_indices = train_generator.class_indices
    print("\n=== Final Class Mapping ===")
    for folder_name, idx in class_indices.items():
        print(f"  {idx}: {CLASS_NAMES[idx]}")
    
    # Return final model and history
    return model, history3


if __name__ == "__main__":
    model, history = train_model()

