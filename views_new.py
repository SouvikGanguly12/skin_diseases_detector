import os
import numpy as np
from datetime import datetime
from django.shortcuts import render
from django.conf import settings
from django.http import HttpResponse
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage

# Import class mapping
from skindiseasesdetector.class_mapping import CLASS_NAMES, DISEASE_INFO

# Get the correct path to the model file
model_path = os.path.join(settings.BASE_DIR, 'skindiseasesdetector', 'ai_model', 'skin_disease_model (4).h5')

# Lazy load the model to avoid startup errors
model = None

def get_model():
    """
    Load the Keras model.
    """
    global model
    if model is None:
        print(f"Loading model from: {model_path}")
        model = load_model(model_path, compile=False)
        print("Model loaded successfully!")
    return model

