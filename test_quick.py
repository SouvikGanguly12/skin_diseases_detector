import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
print("Testing TF1 mode...")
try:
    from tensorflow.keras.models import load_model
    m = load_model(r'skindiseasesdetector/ai_model/skin_disease_model (3).h5', compile=False)
    print("SUCCESS with model 3!")
except Exception as e:
    print(f"Failed: {e}")

