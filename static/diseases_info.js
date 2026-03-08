/**
 * Skin Diseases Information JavaScript
 * Handles displaying disease information when selected from the dropdown
 */

// Disease information database - matches CLASS_NAMES from class_mapping.py
const diseaseInfoData = {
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
};

/**
 * Display disease information in a modal
 * @param {string} diseaseName - The name of the disease to display
 */
function showDiseaseInfo(diseaseName) {
    const info = diseaseInfoData[diseaseName];
    
    if (!info) {
        alert('Disease information not found.');
        return;
    }
    
    // Build the HTML content for the modal
    let content = `
        <div class="modal fade" id="diseaseInfoModal" tabindex="-1" aria-labelledby="diseaseInfoModalLabel" aria-hidden="true">
            <div class="modal-dialog modal-lg modal-dialog-scrollable">
                <div class="modal-content">
                    <div class="modal-header bg-primary text-white">
                        <h5 class="modal-title" id="diseaseInfoModalLabel">${diseaseName}</h5>
                        <button type="button" class="btn-close btn-close-white" data-bs-dismiss="modal" aria-label="Close"></button>
                    </div>
                    <div class="modal-body">
                        <div class="mb-4">
                            <h6 class="text-primary fw-bold">Description</h6>
                            <p>${info.description}</p>
                        </div>
                        
                        <div class="mb-4">
                            <h6 class="text-warning fw-bold">Common Symptoms</h6>
                            <ul class="list-group list-group-flush">
                                ${info.symptoms.map(symptom => `<li class="list-group-item"><i class="fas fa-circle-check text-success me-2"></i>${symptom}</li>`).join('')}
                            </ul>
                        </div>
                        
                        <div class="mb-4">
                            <h6 class="text-danger fw-bold">Risk Factors</h6>
                            <ul class="list-group list-group-flush">
                                ${info.risk_factors.map(risk => `<li class="list-group-item"><i class="fas fa-triangle-exclamation text-warning me-2"></i>${risk}</li>`).join('')}
                            </ul>
                        </div>
                        
                        <div class="mb-3">
                            <h6 class="text-success fw-bold">Treatment Options</h6>
                            <ul class="list-group list-group-flush">
                                ${info.treatment.map(treatment => `<li class="list-group-item"><i class="fas fa-user-md text-primary me-2"></i>${treatment}</li>`).join('')}
                            </ul>
                        </div>
                    </div>
                    <div class="modal-footer">
                        <button type="button" class="btn btn-secondary" data-bs-dismiss="modal">Close</button>
                    </div>
                </div>
            </div>
        </div>
    `;
    
    // Remove existing modal if any
    const existingModal = document.getElementById('diseaseInfoModal');
    if (existingModal) {
        existingModal.remove();
    }
    
    // Add the modal to the body
    document.body.insertAdjacentHTML('beforeend', content);
    
    // Show the modal
    const modal = new bootstrap.Modal(document.getElementById('diseaseInfoModal'));
    modal.show();
}

/**
 * Alternative function to display disease info as a formatted alert
 * @param {string} diseaseName - The name of the disease to display
 */
function showDiseaseInfoAlert(diseaseName) {
    const info = diseaseInfoData[diseaseName];
    
    if (!info) {
        alert('Disease information not found.');
        return;
    }
    
    let message = `${diseaseName}\n\n`;
    message += `DESCRIPTION:\n${info.description}\n\n`;
    message += `SYMPTOMS:\n${info.symptoms.map(s => '• ' + s).join('\n')}\n\n`;
    message += `RISK FACTORS:\n${info.risk_factors.map(r => '• ' + r).join('\n')}\n\n`;
    message += `TREATMENT:\n${info.treatment.map(t => '• ' + t).join('\n')}`;
    
    alert(message);
}

/**
 * Get list of all available diseases
 * @returns {string[]} Array of disease names
 */
function getAvailableDiseases() {
    return Object.keys(diseaseInfoData);
}

/**
 * Search for disease by name (partial match)
 * @param {string} query - Search query
 * @returns {Object[]} Array of matching diseases
 */
function searchDiseases(query) {
    const results = [];
    const lowerQuery = query.toLowerCase();
    
    for (const [name, info] of Object.entries(diseaseInfoData)) {
        if (name.toLowerCase().includes(lowerQuery)) {
            results.push({ name: name, info: info });
        }
    }
    
    return results;
}

// Initialize when DOM is ready
document.addEventListener('DOMContentLoaded', function() {
    console.log('Disease Info JavaScript loaded successfully!');
    console.log('Available diseases:', getAvailableDiseases().join(', '));
});

