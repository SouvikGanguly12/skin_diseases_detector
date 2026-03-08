import os
import tensorflow as tf
print(f'TensorFlow version: {tf.__version__}')

# Test each model file
model_files = [
    'skindiseasesdetector/ai_model/skin_disease_model (3).h5',
    'skindiseasesdetector/ai_model/skin_disease_model (4).h5',
    'skindiseasesdetector/ai_model/skin_disease_model (4)_converted.h5',
    'skindiseasesdetector/ai_model/skin_disease_model (4)_fixed_v2_temp.h5',
]

from tensorflow.keras.models import load_model

for mf in model_files:
    print(f'\nTrying: {mf}')
    if os.path.exists(mf):
        try:
            m = load_model(mf, compile=False)
            print(f'  SUCCESS! Output shape: {m.output_shape}')
        except Exception as e:
            print(f'  FAILED: {str(e)[:100]}')
    else:
        print('  File not found')

