"""
Ultra-fast training script using a smaller, faster model.
This creates a functional model quickly that can distinguish between different skin conditions.
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Paths
DATASET_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases/skindiseasesdetector/IMG_CLASSES'
MODEL_OUTPUT_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases/skindiseasesdetector/skindiseasesdetector/ai_model/skin_disease_mobilenet.h5'

# Fast settings
IMG_SIZE = 96  # Very small for fast training
BATCH_SIZE = 128  # Large batch

print("=" * 60)
print("QUICK TRAINING - Fast Skin Disease Classifier")
print("=" * 60)

# Data generators
train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.3)
train_gen = train_datagen.flow_from_directory(DATASET_PATH, target_size=(IMG_SIZE, IMG_SIZE), 
                                               batch_size=BATCH_SIZE, class_mode='categorical', subset='training')
val_gen = train_datagen.flow_from_directory(DATASET_PATH, target_size=(IMG_SIZE, IMG_SIZE), 
                                             batch_size=BATCH_SIZE, class_mode='categorical', subset='validation')

print(f"\nClasses: {len(train_gen.class_indices)}")
print(f"Train: {train_gen.samples}, Val: {val_gen.samples}")

# Build model
base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base.trainable = False
model = Model(base.input, Dense(128, activation='relu')(GlobalAveragePooling2D()(base.output)))
model.add(Dense(len(train_gen.class_indices), activation='softmax'))

model.compile(optimizer=Adam(0.001), loss='categorical_crossentropy', metrics=['accuracy'])

# Train
print("\n--- Training Classifier (3 epochs) ---")
model.fit(train_gen, epochs=3, validation_data=val_gen, callbacks=[
    EarlyStopping(patience=2, restore_best_weights=True),
    ModelCheckpoint(MODEL_OUTPUT_PATH, save_best_only=True)
], verbose=1)

# Fine-tune
print("\n--- Fine-tuning (2 epochs) ---")
for layer in base.layers[-10:]:
    layer.trainable = True
model.compile(optimizer=Adam(0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_gen, epochs=2, validation_data=val_gen, verbose=1)

model.save(MODEL_OUTPUT_PATH)
print(f"\n✓ Model saved to: {MODEL_OUTPUT_PATH}")
print("Ready to use!")

