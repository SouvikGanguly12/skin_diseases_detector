import h5py
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

model_path = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases/skindiseasesdetector/skindiseasesdetector/ai_model/skin_disease_model (4).h5'

print("=== H5 File Structure ===")

with h5py.File(model_path, 'r') as f:
    def print_structure(name, obj):
        indent = "  " * name.count('/')
        print(f"{indent}{name}: {type(obj).__name__}")
    
    f.visititems(print_structure)
    
    # Check for model_weights
    if 'model_weights' in f:
        print("\n=== model_weights keys ===")
        for key in f['model_weights'].keys():
            print(f"  {key}")

