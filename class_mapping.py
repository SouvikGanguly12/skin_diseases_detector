"""
Class mapping for skin disease classification.
This ensures consistency between training and prediction.
"""

# Class names in the same order as the training data generators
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

# Disease information database
DISEASE_INFO = {
    "Eczema": {
        "description": "Eczema (dermatitis) is a condition that makes your skin red, inflamed, and itchy. It's a common condition that can affect people of all ages, but is most common in children.",
        "symptoms": [
            "Dry, scaly skin",
            "Redness and inflammation",
            "Intense itching",
            "Small raised bumps",
            "Cracked or thickened skin",
            "Sensitivity to irritants"
        ],
        "treatment": [
            "Moisturizing regularly",
            "Topical corticosteroids",
            "Topical calcineurin inhibitors",
            "Antihistamines for itching",
            "Avoiding triggers",
            "Phototherapy"
        ],
        "risk_factors": [
            "Family history of eczema",
            "Asthma or hay fever",
            "Dry skin",
            "Stress",
            "Exposure to irritants",
            "Climate changes"
        ]
    },
    "Melanoma": {
        "description": "Melanoma is the most serious type of skin cancer, which develops in melanocytes - the cells that produce melanin. It can occur anywhere on the body, including areas not exposed to the sun.",
        "symptoms": [
            "A change in an existing mole",
            "Development of a new pigmented or unusual-looking growth",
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
    "Atopic Dermatitis": {
        "description": "Atopic dermatitis is the most common type of eczema, a chronic condition that causes itchy, inflamed skin. It often begins in childhood and can persist into adulthood.",
        "symptoms": [
            "Dry, scaly skin",
            "Intense itching, especially at night",
            "Red to brownish-gray patches",
            "Small raised bumps that leak fluid when scratched",
            "Thickened, cracked skin",
            "Raw, sensitive skin from scratching"
        ],
        "treatment": [
            "Moisturizers and emollients",
            "Topical corticosteroids",
            "Topical calcineurin inhibitors",
            "Wet wrap therapy",
            "Antihistamines",
            "Light therapy (phototherapy)"
        ],
        "risk_factors": [
            "Family history of atopic disease",
            "Asthma or hay fever",
            "Young age",
            "Dry skin",
            "Stress",
            "Exposure to allergens"
        ]
    },
    "Basal Cell Carcinoma": {
        "description": "Basal cell carcinoma is the most common form of skin cancer, accounting for about 80% of non-melanoma skin cancers. It originates in the basal cells of the skin.",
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
    "Melanocytic Nevi": {
        "description": "Melanocytic nevi (moles) are common benign skin growths composed of melanocytes. They can appear anywhere on the body and are usually harmless.",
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
    "Benign Keratosis": {
        "description": "Benign keratosis (seborrheic keratosis) is a common noncancerous skin growth that appears as a waxy, stuck-on wart-like lesion.",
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
    "Psoriasis": {
        "description": "Psoriasis is a skin disease that causes red, itchy, scaly patches most commonly on the knees, elbows, trunk, and scalp. It's a common, long-term condition with no cure.",
        "symptoms": [
            "Red patches of skin covered with silvery scales",
            "Dry, cracked skin that may bleed",
            "Thickened nails",
            "Stiff and swollen joints",
            "Small scaling spots",
            "Itching and burning sensations"
        ],
        "treatment": [
            "Topical corticosteroids",
            "Vitamin D analogues",
            "Phototherapy",
            "Systemic medications",
            "Biologics",
            "Lifestyle changes and home remedies"
        ],
        "risk_factors": [
            "Family history",
            "Stress",
            "Infections",
            "Obesity",
            "Smoking",
            "Alcohol consumption"
        ]
    },
    "Seborrheic Keratoses": {
        "description": "Seborrheic keratoses are noncancerous skin growths that appear as waxy, stuck-on patches. They're common as people age.",
        "symptoms": [
            "Waxy, stuck-on appearance",
            "Round or oval shape",
            "Varying colors from light tan to black",
            "Rough or grainy texture",
            "May appear on face, chest, shoulders, or back",
            "Usually painless but can be itchy"
        ],
        "treatment": [
            "No treatment needed for most cases",
            "Cryotherapy",
            "Curettage",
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
    "Tinea Ringworm": {
        "description": "Tinea (ringworm) is a fungal infection of the skin that causes a characteristic circular rash. It's not caused by a worm but by a fungus.",
        "symptoms": [
            "Red, circular rash with raised edges",
            "Itching and discomfort",
            "Scaling and peeling skin",
            "Hair loss in affected area",
            "Cracked or broken skin",
            "Spread to other areas"
        ],
        "treatment": [
            "Antifungal creams (clotrimazole, miconazole)",
            "Oral antifungal medications",
            "Keeping area dry and clean",
            "Avoiding scratching",
            "Washing hands frequently",
            "Disinfecting surfaces"
        ],
        "risk_factors": [
            "Close contact with infected person or animal",
            "Sharing personal items",
            "Warm, humid climate",
            "Participation in contact sports",
            "Weakened immune system",
            "Wet skin for prolonged periods"
        ]
    },
    "Warts": {
        "description": "Warts are small, grainy skin growths that occur when the skin is infected with one of the many viruses in the human papillomavirus (HPV) family.",
        "symptoms": [
            "Small, fleshy, grainy bumps",
            "Rough to the touch",
            "May have black dots (clotted blood vessels)",
            "Can appear on hands, fingers, near nails",
            "May spread to other areas",
            "Usually painless"
        ],
        "treatment": [
            "Salicylic acid treatments",
            "Freezing (cryotherapy)",
            "Cantharidin (blister beetle extract)",
            "Surgical removal",
            "Laser treatment",
            "Imiquimod (immune response modifier)"
        ],
        "risk_factors": [
            "Weakened immune system",
            "Damaged or wet skin",
            "Walking barefoot in public areas",
            "Sharing towels or razors",
            "Children and young adults",
            "Cuticles or hangnails"
        ]
    }
}

