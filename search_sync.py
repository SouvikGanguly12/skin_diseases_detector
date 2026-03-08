import h5py

MODEL_PATH = r'c:/Users/User/OneDrive/Desktop/skin_diseases_detector-main/skin_diseases_detector-main/Skin Diseases\skindiseasesdetector\skindiseasesdetector\ai_model\skin_disease_model (4).h5'

def search(name, obj):
    print(name)

with h5py.File(MODEL_PATH, 'r') as f:
    f.visititems(search)

