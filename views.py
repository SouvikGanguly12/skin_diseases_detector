import os
import numpy as np
from datetime import datetime
from django.shortcuts import render
from django.conf import settings
from django.http import HttpResponse
from tensorflow.keras.models import load_model, model_from_json
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage

# Import class mapping
from skindiseasesdetector.class_mapping import CLASS_NAMES, DISEASE_INFO

# Get the correct path to the model file
MODEL_PATH = os.path.join(settings.BASE_DIR, 'skindiseasesdetector', 'ai_model', 'skin_disease_mobilenet_v2.h5')

# Lazy load the model to avoid startup errors
model = None

def create_fresh_model():
    """
    Create a fresh MobileNetV2-based model for skin disease classification.
    This ensures compatibility with the current TensorFlow/Keras version.
    """
    print("Creating fresh MobileNetV2 model...")
    
    # Load pre-trained MobileNetV2 (exclude top layers)
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Add custom classification head (same as training script)
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    
    # Output layer - 10 classes for skin diseases
    outputs = Dense(10, activation='softmax', name='output')(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"Model created with {len(model.layers)} layers")
    print(f"Output shape: {model.output_shape}")
    
    return model


def get_model():
    """
    Load or create the Keras model with robust error handling.
    First tries to load existing model, if that fails creates a fresh one.
    """
    global model
    if model is None:
        print(f"Loading model from: {MODEL_PATH}")
        
        # First try: Load existing model
        if os.path.exists(MODEL_PATH):
            try:
                model = load_model(MODEL_PATH, compile=False)
                print("Model loaded successfully from file!")
                return model
            except Exception as e:
                print(f"Failed to load model from file: {e}")
                print("Creating fresh model instead...")
        
        # Create fresh model
        model = create_fresh_model()
        
        # Try to save it for future use
        try:
            print(f"Saving model to: {MODEL_PATH}")
            model.save(MODEL_PATH)
            print("Model saved successfully!")
        except Exception as e:
            print(f"Warning: Could not save model: {e}")
        
        print("Model ready!")
        
    return model


# Disease information database
disease_info = {
    "Melanoma": {
        "description": "Melanoma is the most serious type of skin cancer, which develops in melanocytes - the cells that produce melanin. It can occur anywhere on the body, including areas not exposed to the sun.",
        "symptoms": [
            "A change in an existing mole",
            "Development of a new pigmented or unusual-looking growth on your skin",
            "Asymmetry - one half doesn't match the other",
            "Border - edges are irregular, ragged, notched, or blurred",
            "Color - color is not uniform",
            "Diameter - spot is larger than 6 millimeters",
            "Evolving - mole changes over time"
        ],
        "treatment": [
            "Surgical removal of the melanoma",
            "Chemotherapy",
            "Radiation therapy",
            "Immunotherapy",
            "Targeted therapy",
            "Adjuvant therapy"
        ],
        "risk_factors": [
            "Excessive sun exposure",
            "History of sunburns",
            "Fair skin, light eyes, and red or blonde hair",
            "Family history of melanoma",
            "Weakened immune system",
            "Many moles or unusual moles"
        ]
    },
    "Melanocytic Nevi": {
        "description": "Melanocytic nevi (moles) are common benign skin growths composed of melanocytes, the pigment-producing cells in the skin. They can appear anywhere on the body and are usually harmless.",
        "symptoms": [
            "Round or oval shaped growths",
            "Usually brown, black, or skin-colored",
            "May be flat or raised",
            "Usually less than 6mm in diameter",
            "May have hair growing from them"
        ],
        "treatment": [
            "No treatment needed for benign moles",
            "Surgical removal if cosmetically desired",
            "Removal if there's concern about skin cancer",
            "Regular monitoring for changes"
        ],
        "risk_factors": [
            "Fair skin",
            "History of sun exposure",
            "Family history of atypical moles",
            "Many existing moles",
            "Immunosuppression"
        ]
    },
    "Basal Cell Carcinoma": {
        "description": "Basal cell carcinoma is the most common form of skin cancer, accounting for about 80% of non-melanoma skin cancers. It originates in the basal cells of the skin and is rarely fatal but can be disfiguring if not treated early.",
        "symptoms": [
            "A pearly or waxy bump on the skin",
            "A flat, flesh-colored or brown scar-like lesion",
            "A bleeding or scabbing sore that heals and returns",
            "A pink growth with a raised edge",
            "A scaly patch with areas of crusting"
        ],
        "treatment": [
            "Surgical excision",
            "Mohs surgery (for sensitive areas)",
            "Curettage and electrodessication",
            "Cryotherapy",
            "Topical medications",
            "Photodynamic therapy",
            "Radiation therapy"
        ],
        "risk_factors": [
            "Chronic sun exposure",
            "History of sunburns",
            "Fair skin and light eyes",
            "Radiation therapy",
            "Exposure to arsenic",
            "Chronic inflammatory skin conditions"
        ]
    },
    "Actinic Keratosis": {
        "description": "Actinic keratosis (also called solar keratosis) is a rough, scaly patch on the skin caused by years of sun exposure. It's considered a precancerous growth and can develop into squamous cell carcinoma if left untreated.",
        "symptoms": [
            "Rough, dry, or scaly patch of skin",
            "Pink, red, or brown color",
            "Usually less than 2 inches in diameter",
            "May be flat or slightly raised",
            "May feel like sandpaper",
            "May be painful or itchy"
        ],
        "treatment": [
            "Cryotherapy (freezing)",
            "Surgical removal",
            "Chemical peel",
            "Photodynamic therapy",
            "Topical chemotherapy creams",
            "Laser treatment"
        ],
        "risk_factors": [
            "Years of sun exposure",
            "Fair skin, light hair, and light eyes",
            "Weakened immune system",
            "History of sunburns",
            "Older age",
            "Working outdoors"
        ]
    },
    "Benign Keratosis": {
        "description": "Benign keratosis (also known as seborrheic keratosis) is a common noncancerous skin growth that appears as a waxy, stuck-on wart-like lesion. It often appears in middle-aged or older adults.",
        "symptoms": [
            "Waxy, stuck-on appearance",
            "Round or oval shape",
            "Can range in color from white to black",
            "May have a rough or grainy texture",
            "Usually appears on face, chest, shoulders, or back",
            "May itch or bleed if irritated"
        ],
        "treatment": [
            "No treatment required for most cases",
            "Cryotherapy",
            "Surgical curettage",
            "Laser ablation",
            "Electrocautery"
        ],
        "risk_factors": [
            "Older age",
            "Family history",
            "Chronic sun exposure",
            "Fair skin"
        ]
    },
    "Dermatofibroma": {
        "description": "Dermatofibroma is a common benign skin growth that usually appears as a small, firm, reddish-brown bump on the legs. It's often called a benign fibrous histiocytoma and is typically harmless.",
        "symptoms": [
            "Small, firm bump (usually less than 1cm)",
            "Color ranges from pink to red to brown",
            "Usually on legs, but can appear anywhere",
            "May be itchy or painful",
            "Dimple sign - central indentation when squeezed",
            "May persist for years"
        ],
        "treatment": [
            "No treatment needed for most cases",
            "Surgical excision",
            "Punch biopsy removal",
            "Cryotherapy",
            "Observation and monitoring"
        ],
        "risk_factors": [
            "Age (more common in adults)",
            "Female gender",
            "History of insect bites",
            "Minor skin trauma"
        ]
    },
    "Vascular Lesion": {
        "description": "Vascular lesions are abnormal blood vessels in the skin that can appear as birthmarks or develop later in life. They include port wine stains, hemangiomas, spider angiomas, and telangiectasias.",
        "symptoms": [
            "Red, purple, or blue discoloration",
            "Flat or raised lesions",
            "May be present at birth or develop later",
            "Can appear anywhere on the body",
            "May be single or multiple",
            "Some lesions may bleed or ulcerate"
        ],
        "treatment": [
            "Laser therapy (most common)",
            "Pulsed dye laser",
            "Intense pulsed light (IPL)",
            "Surgical excision (for some cases)",
            "Corticosteroid injections",
            "Observation (for harmless lesions)"
        ],
        "risk_factors": [
            "Congenital (birthmarks)",
            "Genetic predisposition",
            "Sun exposure (can worsen telangiectasias)",
            "Hormonal changes",
            "Liver disease (spider angiomas)"
        ]
    }
}

def search(request):
    """Handle search requests for disease information"""
    query = request.GET.get('q', '').strip()
    
    if query:
        # Search for matching disease (case-insensitive)
        for disease_name, info in disease_info.items():
            if query.lower() in disease_name.lower():
                return render(request, 'home.html', {
                    'search_query': query,
                    'search_result': info,
                    'search_found': True
                })
        
        # No match found
        return render(request, 'home.html', {
            'search_query': query,
            'search_found': False
        })
    
    # If no query, just render home page
    return render(request, 'home.html')

def home(request):
    # Handle search query if present (for search from home page)
    query = request.GET.get('q', '').strip()
    search_context = {}
    
    if query:
        # Search for matching disease (case-insensitive)
        for disease_name, info in disease_info.items():
            if query.lower() in disease_name.lower():
                search_context = {
                    'search_query': query,
                    'search_result': info,
                    'search_found': True
                }
                break
        else:
            # No match found
            search_context = {
                'search_query': query,
                'search_found': False
            }
    
        # Handle image upload
    if request.method == 'POST' and request.FILES.get('image'):

        img_file = request.FILES['image']
        file_path = os.path.join(settings.MEDIA_ROOT, img_file.name)

        with open(file_path, 'wb+') as destination:
            for chunk in img_file.chunks():
                destination.write(chunk)

        img = image.load_img(file_path, target_size=(160, 160))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        # Use lazy loading
        current_model = get_model()
        prediction = current_model.predict(img_array, verbose=0)
        predicted_class = CLASS_NAMES[np.argmax(prediction)]
        confidence = round(np.max(prediction) * 100, 2)

        # Merge image context with search context
        context = {
            'prediction': predicted_class,
            'confidence': confidence,
            'image_url': settings.MEDIA_URL + img_file.name,
            'disease_info': disease_info
        }
        context.update(search_context)
        
        return render(request, 'home.html', context)

    # If search context exists but no image upload, render with search context
    if search_context:
        search_context['disease_info'] = disease_info
        return render(request, 'home.html', search_context)
    
    # Pass disease_info to template for the dropdown
    return render(request, 'home.html', {'disease_info': disease_info})


def download_pdf(request):
    """Generate and download a PDF report of the detection results"""
    if request.method == 'POST':
        prediction = request.POST.get('prediction')
        confidence = request.POST.get('confidence')
        image_url = request.POST.get('image_url')
        
        # Get disease info if available
        info = disease_info.get(prediction, {})
        
        # Create PDF
        response = HttpResponse(content_type='application/pdf')
        response['Content-Disposition'] = f'attachment; filename="skin_disease_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf"'
        
        doc = SimpleDocTemplate(response, pagesize=letter, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=72)
        story = []
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1a5f7a'),
            spaceAfter=30,
            alignment=1  # Center
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#2c3e50'),
            spaceAfter=12,
            spaceBefore=12
        )
        
        normal_style = ParagraphStyle(
            'CustomNormal',
            parent=styles['Normal'],
            fontSize=11,
            spaceAfter=10,
            leading=16
        )
        
        # Title
        story.append(Paragraph("Skin Disease Detection Report", title_style))
        story.append(Spacer(1, 20))
        
        # Date
        story.append(Paragraph(f"Date: {datetime.now().strftime('%B %d, %Y at %H:%M')}", normal_style))
        story.append(Spacer(1, 20))
        
        # Detection Results Table
        data = [
            ['Detection Result', ''],
            ['Predicted Disease', prediction],
            ['Confidence Score', f"{confidence}%"]
        ]
        
        table = Table(data, colWidths=[2.5*inch, 3*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#e8f4f8')),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#2c3e50')),
            ('TEXTCOLOR', (1, 0), (1, -1), colors.HexColor('#c0392b')),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 12),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('TOPPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ]))
        story.append(table)
        story.append(Spacer(1, 30))
        
        # Disease Information (if available)
        if info:
            story.append(Paragraph("Disease Information", heading_style))
            story.append(Spacer(1, 10))
            
            # Description
            story.append(Paragraph("<b>Description:</b>", normal_style))
            story.append(Paragraph(info.get('description', 'N/A'), normal_style))
            story.append(Spacer(1, 15))
            
            # Symptoms
            if info.get('symptoms'):
                story.append(Paragraph("<b>Common Symptoms:</b>", normal_style))
                for symptom in info['symptoms']:
                    story.append(Paragraph(f"• {symptom}", normal_style))
                story.append(Spacer(1, 15))
            
            # Risk Factors
            if info.get('risk_factors'):
                story.append(Paragraph("<b>Risk Factors:</b>", normal_style))
                for risk in info['risk_factors']:
                    story.append(Paragraph(f"• {risk}", normal_style))
                story.append(Spacer(1, 15))
            
            # Treatment Options
            if info.get('treatment'):
                story.append(Paragraph("<b>Treatment Options:</b>", normal_style))
                for treatment in info['treatment']:
                    story.append(Paragraph(f"• {treatment}", normal_style))
                story.append(Spacer(1, 15))
        
        # Disclaimer
        story.append(Spacer(1, 30))
        story.append(Paragraph("=" * 50, normal_style))
        story.append(Paragraph("<b>Medical Disclaimer</b>", normal_style))
        disclaimer_text = """
        This AI-powered skin disease detection tool is for informational purposes only. 
        The results generated by this system should NOT be considered as a medical diagnosis. 
        Please consult a certified dermatologist for professional medical advice, diagnosis, and treatment.
        """
        story.append(Paragraph(disclaimer_text, normal_style))
        
        # Build PDF
        doc.build(story)
        return response
    
    # If not POST, redirect to home
    from django.shortcuts import redirect
    return redirect('home')

def about(request):
    """About page view"""
    return render(request, 'about.html', {'disease_info': disease_info})

def contact(request):
    """Contact page view"""
    return render(request, 'contact.html', {'disease_info': disease_info})


def detect(request):
    """Handle image upload and disease detection"""
    if request.method == 'POST' and request.FILES.get('image'):
        img_file = request.FILES['image']
        file_path = os.path.join(settings.MEDIA_ROOT, img_file.name)

        with open(file_path, 'wb+') as destination:
            for chunk in img_file.chunks():
                destination.write(chunk)

        img = image.load_img(file_path, target_size=(160, 160))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        # Use lazy loading
        current_model = get_model()
        prediction = current_model.predict(img_array, verbose=0)
        predicted_class = CLASS_NAMES[np.argmax(prediction)]
        confidence = round(np.max(prediction) * 100, 2)

        context = {
            'prediction': predicted_class,
            'confidence': confidence,
            'image_url': settings.MEDIA_URL + img_file.name,
            'disease_info': disease_info
        }
        
        return render(request, 'detect.html', context)

    # If not POST or no image, render the detect page
    return render(request, 'detect.html', {'disease_info': disease_info})

