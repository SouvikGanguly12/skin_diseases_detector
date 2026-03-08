"""
Script to convert legacy model weights to a usable model.
This recreates the model architecture and loads the weights.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import h5py

# Paths
MODEL_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases/skindiseasesdetector/skindiseasesdetector/ai_model/skin_disease_model (4).h5'
OUTPUT_PATH = MODEL_PATH.replace('.h5', '_fixed.h5')

def create_model():
    """
    Create an EfficientNetB0-like model for skin disease classification.
    Based on the layer names found in the h5 file.
    """
    # Input
    inputs = keras.Input(shape=(224, 224, 3))
    
    # Rescaling layer (found as rescaling_5 in weights)
    x = layers.Rescaling(1./255)(inputs)
    
    # Normalization layer (found as normalization_3 in weights)
    # This appears to be a preprocessing layer
    x = layers.Normalization(mean=[0.485, 0.456, 0.406], variance=[0.229, 0.224, 0.225])(x)
    
    # Stem
    x = layers.Conv2D(32, 3, strides=2, padding='same', use_bias=False, name='stem_conv')(x)
    x = layers.BatchNormalization(name='stem_bn')(x)
    x = layers.Activation('swish', name='stem_activation')(x)
    
    # Block 1
    x = depthwise_separable_conv(x, 3, 16, stride=1, name='block1a')
    x = layers.BatchNormalization(name='block1a_bn')(x)
    
    # Block 2
    x = depthwise_separable_conv(x, 3, 24, stride=2, name='block2a')
    x = layers.BatchNormalization(name='block2a_bn')(x)
    x = depthwise_separable_conv(x, 3, 24, stride=1, name='block2b')
    x = layers.BatchNormalization(name='block2b_bn')(x)
    
    # Block 3
    x = depthwise_separable_conv(x, 3, 40, stride=2, name='block3a')
    x = layers.BatchNormalization(name='block3a_bn')(x)
    x = depthwise_separable_conv(x, 3, 40, stride=1, name='block3b')
    x = layers.BatchNormalization(name='block3b_bn')(x)
    
    # Block 4
    x = depthwise_separable_conv(x, 3, 80, stride=2, name='block4a')
    x = layers.BatchNormalization(name='block4a_bn')(x)
    x = depthwise_separable_conv(x, 3, 80, stride=1, name='block4b')
    x = layers.BatchNormalization(name='block4b_bn')(x)
    x = depthwise_separable_conv(x, 3, 80, stride=1, name='block4c')
    x = layers.BatchNormalization(name='block4c_bn')(x)
    
    # Block 5
    x = depthwise_separable_conv(x, 3, 112, stride=1, name='block5a')
    x = layers.BatchNormalization(name='block5a_bn')(x)
    x = depthwise_separable_conv(x, 3, 112, stride=1, name='block5b')
    x = layers.BatchNormalization(name='block5b_bn')(x)
    x = depthwise_separable_conv(x, 3, 112, stride=1, name='block5c')
    x = layers.BatchNormalization(name='block5c_bn')(x)
    
    # Block 6
    x = depthwise_separable_conv(x, 3, 192, stride=2, name='block6a')
    x = layers.BatchNormalization(name='block6a_bn')(x)
    x = depthwise_separable_conv(x, 3, 192, stride=1, name='block6b')
    x = layers.BatchNormalization(name='block6b_bn')(x)
    x = depthwise_separable_conv(x, 3, 192, stride=1, name='block6c')
    x = layers.BatchNormalization(name='block6c_bn')(x)
    x = depthwise_separable_conv(x, 3, 192, stride=1, name='block6d')
    x = layers.BatchNormalization(name='block6d_bn')(x)
    
    # Block 7
    x = depthwise_separable_conv(x, 3, 320, stride=1, name='block7a')
    x = layers.BatchNormalization(name='block7a_bn')(x)
    
    # Top
    x = layers.Conv2D(1280, 1, use_bias=False, name='top_conv')(x)
    x = layers.BatchNormalization(name='top_bn')(x)
    x = layers.Activation('swish', name='top_activation')(x)
    
    # Global Average Pooling
    x = layers.GlobalAveragePooling2D(name='global_average_pooling2d_1')(x)
    
    # Dropout
    x = layers.Dropout(0.2, name='dropout_1')(x)
    
    # Output layer (7 classes for skin diseases)
    outputs = layers.Dense(7, activation='softmax', name='dense_1')(x)
    
    model = keras.Model(inputs, outputs, name='skin_disease_model')
    return model


def depthwise_separable_conv(x, kernel_size, filters, stride, name):
    """Depthwise separable convolution block."""
    x = layers.DepthwiseConv2D(kernel_size, strides=stride, padding='same', use_bias=False, name=f'{name}_dwconv')(x)
    x = layers.BatchNormalization(name=f'{name}_bn')(x)
    x = layers.Activation('swish')(x)
    x = layers.Conv2D(filters, 1, use_bias=False, name=f'{name}_expand_conv')(x)
    x = layers.BatchNormalization(name=f'{name}_expand_bn')(x)
    x = layers.Activation('swish')(x)
    return x


def load_weights_manually(model, h5_path):
    """
    Manually load weights from the h5 file.
    Maps the layer names from the h5 file to our model.
    """
    print("Loading weights manually...")
    
    with h5py.File(h5_path, 'r') as f:
        weights_group = f['model_weights']
        
        # Map of h5 layer names to model layer names
        layer_mapping = {
            'stem_conv': 'stem_conv',
            'stem_bn': 'stem_bn',
            'block1a_dwconv': 'block1a_dwconv',
            'block1a_bn': 'block1a_bn',
            'block1a_project_conv': 'block1a_project_conv',
            'block1a_project_bn': 'block1a_project_bn',
            'block2a_dwconv': 'block2a_dwconv',
            'block2a_bn': 'block2a_bn',
            'block2a_expand_conv': 'block2a_expand_conv',
            'block2a_expand_bn': 'block2a_expand_bn',
            'block2a_project_conv': 'block2a_project_conv',
            'block2a_project_bn': 'block2a_project_bn',
            'block2b_dwconv': 'block2b_dwconv',
            'block2b_bn': 'block2b_bn',
            'block2b_expand_conv': 'block2b_expand_conv',
            'block2b_expand_bn': 'block2b_expand_bn',
            'block2b_project_conv': 'block2b_project_conv',
            'block2b_project_bn': 'block2b_project_bn',
            'block3a_dwconv': 'block3a_dwconv',
            'block3a_bn': 'block3a_bn',
            'block3a_expand_conv': 'block3a_expand_conv',
            'block3a_expand_bn': 'block3a_expand_bn',
            'block3a_project_conv': 'block3a_project_conv',
            'block3a_project_bn': 'block3a_project_bn',
            'block3b_dwconv': 'block3b_dwconv',
            'block3b_bn': 'block3b_bn',
            'block3b_expand_conv': 'block3b_expand_conv',
            'block3b_expand_bn': 'block3b_expand_bn',
            'block3b_project_conv': 'block3b_project_conv',
            'block3b_project_bn': 'block3b_project_bn',
            'block4a_dwconv': 'block4a_dwconv',
            'block4a_bn': 'block4a_bn',
            'block4a_expand_conv': 'block4a_expand_conv',
            'block4a_expand_bn': 'block4a_expand_bn',
            'block4a_project_conv': 'block4a_project_conv',
            'block4a_project_bn': 'block4a_project_bn',
            'block4b_dwconv': 'block4b_dwconv',
            'block4b_bn': 'block4b_bn',
            'block4b_expand_conv': 'block4b_expand_conv',
            'block4b_expand_bn': 'block4b_expand_bn',
            'block4b_project_conv': 'block4b_project_conv',
            'block4b_project_bn': 'block4b_project_bn',
            'block4c_dwconv': 'block4c_dwconv',
            'block4c_bn': 'block4c_bn',
            'block4c_expand_conv': 'block4c_expand_conv',
            'block4c_expand_bn': 'block4c_expand_bn',
            'block4c_project_conv': 'block4c_project_conv',
            'block4c_project_bn': 'block4c_project_bn',
            'block5a_dwconv': 'block5a_dwconv',
            'block5a_bn': 'block5a_bn',
            'block5a_expand_conv': 'block5a_expand_conv',
            'block5a_expand_bn': 'block5a_expand_bn',
            'block5a_project_conv': 'block5a_project_conv',
            'block5a_project_bn': 'block5a_project_bn',
            'block5b_dwconv': 'block5b_dwconv',
            'block5b_bn': 'block5b_bn',
            'block5b_expand_conv': 'block5b_expand_conv',
            'block5b_expand_bn': 'block5b_expand_bn',
            'block5b_project_conv': 'block5b_project_conv',
            'block5b_project_bn': 'block5b_project_bn',
            'block5c_dwconv': 'block5c_dwconv',
            'block5c_bn': 'block5c_bn',
            'block5c_expand_conv': 'block5c_expand_conv',
            'block5c_expand_bn': 'block5c_expand_bn',
            'block5c_project_conv': 'block5c_project_conv',
            'block5c_project_bn': 'block5c_project_bn',
            'block6a_dwconv': 'block6a_dwconv',
            'block6a_bn': 'block6a_bn',
            'block6a_expand_conv': 'block6a_expand_conv',
            'block6a_expand_bn': 'block6a_expand_bn',
            'block6a_project_conv': 'block6a_project_conv',
            'block6a_project_bn': 'block6a_project_bn',
            'block6b_dwconv': 'block6b_dwconv',
            'block6b_bn': 'block6b_bn',
            'block6b_expand_conv': 'block6b_expand_conv',
            'block6b_expand_bn': 'block6b_expand_bn',
            'block6b_project_conv': 'block6b_project_conv',
            'block6b_project_bn': 'block6b_project_bn',
            'block6c_dwconv': 'block6c_dwconv',
            'block6c_bn': 'block6c_bn',
            'block6c_expand_conv': 'block6c_expand_conv',
            'block6c_expand_bn': 'block6c_expand_bn',
            'block6c_project_conv': 'block6c_project_conv',
            'block6c_project_bn': 'block6c_project_bn',
            'block6d_dwconv': 'block6d_dwconv',
            'block6d_bn': 'block6d_bn',
            'block6d_expand_conv': 'block6d_expand_conv',
            'block6d_expand_bn': 'block6d_expand_bn',
            'block6d_project_conv': 'block6d_project_conv',
            'block6d_project_bn': 'block6d_project_bn',
            'block7a_dwconv': 'block7a_dwconv',
            'block7a_bn': 'block7a_bn',
            'block7a_expand_conv': 'block7a_expand_conv',
            'block7a_expand_bn': 'block7a_expand_bn',
            'block7a_project_conv': 'block7a_project_conv',
            'block7a_project_bn': 'block7a_project_bn',
            'top_conv': 'top_conv',
            'top_bn': 'top_bn',
            'dense_1': 'dense_1',
        }
        
        # Try to load what we can
        loaded_count = 0
        failed_layers = []
        
        for h5_name, model_name in layer_mapping.items():
            try:
                layer_group = weights_group[h5_name]  # type: ignore[index]
                layer = model.get_layer(model_name)
                
                # Get the weight names inside this layer group
                for weight_name in layer_group.keys():  # type: ignore[attr-defined]
                    weight_subgroup = layer_group[weight_name]  # type: ignore[index]
                    for weight_data_name in weight_subgroup.keys():  # type: ignore[attr-defined]
                        weight_data = weight_subgroup[weight_data_name][()]  # type: ignore[index]
                        
                        # Find corresponding weight in model
                        if weight_data_name == 'kernel':
                            if hasattr(layer, 'kernel'):
                                layer.kernel.assign(weight_data)
                                loaded_count += 1
                        elif weight_data_name == 'bias':
                            if hasattr(layer, 'bias'):
                                layer.bias.assign(weight_data)
                                loaded_count += 1
                        elif weight_data_name == 'gamma':
                            if hasattr(layer, 'gamma'):
                                layer.gamma.assign(weight_data)
                                loaded_count += 1
                        elif weight_data_name == 'beta':
                            if hasattr(layer, 'beta'):
                                layer.beta.assign(weight_data)
                                loaded_count += 1
                        elif weight_data_name == 'moving_mean':
                            if hasattr(layer, 'moving_mean'):
                                layer.moving_mean.assign(weight_data)
                                loaded_count += 1
                        elif weight_data_name == 'moving_variance':
                            if hasattr(layer, 'moving_variance'):
                                layer.moving_variance.assign(weight_data)
                                loaded_count += 1
                                
            except Exception as e:
                failed_layers.append((h5_name, str(e)))
        
        print(f"Loaded {loaded_count} weight tensors")
        if failed_layers:
            print(f"Failed to load {len(failed_layers)} layers")
    
    return model


def main():
    print("=" * 50)
    print("CONVERTING MODEL")
    print("=" * 50)
    
    # Create model
    print("Creating model architecture...")
    model = create_model()
    
    # Load weights
    print(f"Loading weights from: {MODEL_PATH}")
    model = load_weights_manually(model, MODEL_PATH)
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Save model
    print(f"Saving converted model to: {OUTPUT_PATH}")
    model.save(OUTPUT_PATH)
    
    print("\n" + "=" * 50)
    print("MODEL CONVERSION COMPLETE!")
    print("=" * 50)
    print(f"Converted model saved to: {OUTPUT_PATH}")
    print("\nNow update views.py to use this new model!")
    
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

