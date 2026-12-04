"""
Stage 6: Remedy Prediction.

Maps the classified plant disease type and estimated severity level to:
- Cause (pathogen / agent)
- Symptoms (clinical descriptions)
- Remedies (treatment procedures and active fungicide/bactericide ingredients)
- Severity-tailored action plan (combining disease type + damage state).
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class RemedyRecommendation:
    """Output of Stage 6 Remedy Prediction."""

    disease_name: str
    crop_name: str
    is_healthy: bool
    cause: str
    symptoms: List[str]
    remedies: List[str]
    active_ingredients: List[str]
    severity_percentage: float
    severity_grade: str
    severity_action_plan: str


DISEASE_KNOWLEDGE_BASE: Dict[str, Dict[str, object]] = {
    "Apple Black Rot": {
        "crop": "Apple",
        "is_healthy": False,
        "cause": "Fungal disease caused by the pathogen Botryosphaeria obtusa",
        "symptoms": [
            "The first signs of infection are small purple spots on the top of the leaves in the early spring.",
            "These lesions then expand to circles up to 1/4 inch in diameter.",
            "The margins of the lesions will stay purple, the centers turn brown.",
        ],
        "remedies": [
            "Prune infected branches to remove sources of inoculum.",
            "Apply fungicides according to a recommended schedule to protect healthy fruit and foliage from infection.",
            "Fungicides containing active ingredients such as captan, thiophanate-methyl, or mancozeb can be effective against apple black rot.",
        ],
        "active_ingredients": ["captan", "thiophanate-methyl", "mancozeb"],
    },
    "Apple Cedar Rust": {
        "crop": "Apple",
        "is_healthy": False,
        "cause": "Fungus (Gymnosporangium juniperi-virginianae)",
        "symptoms": [
            "Small, pale-yellow spots are present on upper leaf surfaces.",
            "Spots will enlarge and become orange with black specks in the center.",
            "A mass of fungal spikes appears on the undersides of leaves.",
        ],
        "remedies": [
            "Spectracide Immunox Multi-Purpose Fungicide should be sprayed every 7–10 days during the period of infection.",
            "After that, no longer need to treat tree for the rest of the year.",
        ],
        "active_ingredients": ["Spectracide Immunox Multi-Purpose Fungicide (myclobutanil)"],
    },
    "Tomato Bacterial Spot": {
        "crop": "Tomato",
        "is_healthy": False,
        "cause": "Bacteria, primarily Xanthomonas spp with Xanthomonas vesicatoria pathogens",
        "symptoms": [
            "Leaf spots are usually 1/16 inch, and dark.",
            "Lesions are numerous upon a leaf.",
            "Tissue may be chlorotic (yellow).",
        ],
        "remedies": [
            "Copper-based fungicides and bactericides are commonly used to manage bacterial spot.",
            "Remove and destroy infected plant debris promptly to reduce overwintering sources of bacteria.",
        ],
        "active_ingredients": ["copper-based fungicides", "copper bactericides"],
    },
    "Corn Common Rust": {
        "crop": "Corn",
        "is_healthy": False,
        "cause": "Fungus - Puccinia sorghi",
        "symptoms": [
            "Early symptoms of common rust are chlorotic flecks on the leaf surface.",
            "Soon develop into powdery, brick-red pustules as the spores break through the leaf surface.",
            "Pustules are oval or elongated, about 1/8 inch long, and scattered sparsely or clustered together.",
        ],
        "remedies": [
            "Fungicides can be applied to control common rust. Fungicides containing active ingredients such as azoxystrobin, propiconazole, or triazole are effective against rust diseases.",
            "Practice crop rotation to break the disease cycle.",
        ],
        "active_ingredients": ["azoxystrobin", "propiconazole", "triazole"],
    },
    "Apple Healthy": {
        "crop": "Apple",
        "is_healthy": True,
        "cause": "No pathogen detected (Healthy foliage)",
        "symptoms": [
            "Uniform green lamina with intact venation and no necrotic or chlorotic lesions."
        ],
        "remedies": [
            "No chemical fungicide treatment required.",
            "Maintain standard orchard irrigation, canopy airflow pruning, and routine preventive monitoring.",
        ],
        "active_ingredients": [],
    },
    "Tomato Healthy": {
        "crop": "Tomato",
        "is_healthy": True,
        "cause": "No pathogen detected (Healthy foliage)",
        "symptoms": [
            "Healthy green compound leaflets with no bacterial spots or chlorosis."
        ],
        "remedies": [
            "No bactericide or fungicide treatment required.",
            "Continue drip irrigation (avoiding overhead foliage wetting) and routine crop scouting.",
        ],
        "active_ingredients": [],
    },
    "Corn Healthy": {
        "crop": "Corn",
        "is_healthy": True,
        "cause": "No pathogen detected (Healthy foliage)",
        "symptoms": [
            "Healthy green leaf blade with parallel venation and no rust pustules."
        ],
        "remedies": [
            "No fungicide application required.",
            "Continue balanced nitrogen nutrition and standard seasonal crop rotation.",
        ],
        "active_ingredients": [],
    },
}


class Stage6RemedyPredictor:
    """
    Predicts tailored remedies based on the identified disease class and
    pixel-level damage severity percentage.
    """

    def predict(
        self,
        disease_name: str,
        severity_percentage: float,
        severity_grade: str,
    ) -> RemedyRecommendation:
        entry = DISEASE_KNOWLEDGE_BASE.get(disease_name)
        if entry is None:
            for key, val in DISEASE_KNOWLEDGE_BASE.items():
                if key.lower() in disease_name.lower() or disease_name.lower() in key.lower():
                    entry = val
                    disease_name = key
                    break

        if entry is None:
            entry = {
                "crop": "Unknown",
                "is_healthy": False,
                "cause": "Unclassified plant pathogen",
                "symptoms": ["Visible foliar lesions detected on leaf surface."],
                "remedies": ["Consult local agricultural extension for targeted fungicide/bactericide assay."],
                "active_ingredients": ["broad-spectrum fungicide"],
            }

        is_healthy = bool(entry["is_healthy"])
        if is_healthy or severity_percentage <= 0.5:
            action_plan = (
                f"Leaf is healthy ({severity_percentage:.2f}% affected area). "
                "No fungicide/bactericide spray needed; continue preventive field monitoring."
            )
        elif severity_percentage < 20.0:
            action_plan = (
                f"Mild infection ({severity_percentage:.2f}% leaf area affected). "
                "Spot-treat affected foliage on a 10–14 day preventive schedule and prune/remove early lesions."
            )
        elif severity_percentage < 50.0:
            action_plan = (
                f"Moderate infection ({severity_percentage:.2f}% leaf area affected). "
                "Apply full-coverage recommended fungicide/bactericide every 7–10 days and remove infected plant debris."
            )
        else:
            action_plan = (
                f"Severe infection ({severity_percentage:.2f}% leaf area affected). "
                "Immediate intervention required: remove heavily damaged leaves/branches to halt spore spread, "
                "apply full-rate targeted treatment immediately, and enforce strict crop sanitation/rotation."
            )

        return RemedyRecommendation(
            disease_name=disease_name,
            crop_name=str(entry["crop"]),
            is_healthy=is_healthy,
            cause=str(entry["cause"]),
            symptoms=list(entry["symptoms"]),
            remedies=list(entry["remedies"]),
            active_ingredients=list(entry["active_ingredients"]),
            severity_percentage=round(float(severity_percentage), 2),
            severity_grade=severity_grade,
            severity_action_plan=action_plan,
        )
