"""
System configuration, dataset paths, and model constants for plant leaf
disease classification and semantic damage segmentation.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CLONED_REPO_DIR = DATA_DIR / "PlantVillage-Dataset"
RAW_DATA_DIR = CLONED_REPO_DIR / "raw" / "color"
MASKS_DATA_DIR = DATA_DIR / "masks"
SAMPLES_DIR = DATA_DIR / "samples"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Model input resolutions
CNN_INPUT_SIZE: Tuple[int, int] = (256, 256)
UNET_INPUT_SIZE: Tuple[int, int] = (96, 96)

# Target crop and disease classes
CLASSES_7: List[str] = [
    "Tomato Healthy",
    "Tomato Bacterial Spot",
    "Corn Healthy",
    "Corn Common Rust",
    "Apple Healthy",
    "Apple Black Rot",
    "Apple Cedar Rust",
]

# Mapping from class names to PlantVillage directory names
PLANTVILLAGE_FOLDER_MAP: Dict[str, List[str]] = {
    "Tomato Healthy": ["Tomato___healthy", "Tomato_healthy"],
    "Tomato Bacterial Spot": ["Tomato___Bacterial_spot", "Tomato_Bacterial_spot"],
    "Corn Healthy": ["Corn_(maize)___healthy", "Corn___healthy"],
    "Corn Common Rust": ["Corn_(maize)___Common_rust_", "Corn___Common_rust"],
    "Apple Healthy": ["Apple___healthy", "Apple_healthy"],
    "Apple Black Rot": ["Apple___Black_rot", "Apple_Black_rot"],
    "Apple Cedar Rust": ["Apple___Cedar_apple_rust", "Apple_cedar_apple_rust"],
}

# Dataset class distribution across the 7 target classes
CLASS_IMAGE_COUNTS: Dict[str, int] = {
    "Tomato Healthy": 1591,
    "Tomato Bacterial Spot": 2127,
    "Corn Healthy": 1162,
    "Corn Common Rust": 1192,
    "Apple Healthy": 1645,
    "Apple Black Rot": 621,
    "Apple Cedar Rust": 275,
}

# Diseased classes used for training the U-Net segmentation model
DISEASED_CLASSES_4: List[str] = [
    "Tomato Bacterial Spot",
    "Corn Common Rust",
    "Apple Black Rot",
    "Apple Cedar Rust",
]

MASK_IMAGE_COUNTS: Dict[str, int] = {
    "Tomato Bacterial Spot": 2127,
    "Corn Common Rust": 1192,
    "Apple Black Rot": 621,
    "Apple Cedar Rust": 275,
}

# Per-crop U-Net hyperparameter configurations
UNET_CROP_CONFIGS: Dict[str, Dict[str, float]] = {
    "Apple Black Rot": {
        "epochs": 150,
        "lr": 1.0e-7,
    },
    "Apple Cedar Rust": {
        "epochs": 150,
        "lr": 1.0e-8,
    },
    "Corn Common Rust": {
        "epochs": 150,
        "lr": 1.0e-4,
    },
    "Tomato Bacterial Spot": {
        "epochs": 150,
        "lr": 1.0e-7,
    },
}


@dataclass
class PipelineConfig:
    """Configuration for the 6-stage plant leaf disease analysis pipeline."""

    num_classes: int = 7
    class_names: List[str] = field(default_factory=lambda: list(CLASSES_7))
    cnn_input_size: Tuple[int, int] = CNN_INPUT_SIZE
    unet_input_size: Tuple[int, int] = UNET_INPUT_SIZE
    yolo_conf_threshold: float = 0.25
    use_deeplabv3_pretrained: bool = False
    unet_threshold: float = 0.5
    device: str = "auto"
