"""
End-to-End 6-Stage Plant Leaf Disease Classification and Damage Detection Pipeline.

Orchestrates:
1. Stage 1: Object Detection (YOLOv8 leaf detection & cropping from field image)
2. Stage 2: Data Preprocessing & ROI Selection (resizing, denoising, CLAHE, DeepLabV3+ background removal)
3. Stage 3: Disease Categorization (CNN classification across Tomato, Corn, Apple classes)
4. Stage 4: Damaged Area Segmentation (96x96 U-Net++ lesion segmentation + Otsu ground truth)
5. Stage 5: Severity Estimation (Edge Detection Thresholding & pixel counting: Affected / Total * 100)
6. Stage 6: Remedy Prediction (Cause, clinical symptoms, fungicides/bactericides, severity action plan)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import CHECKPOINTS_DIR, CLASSES_7
from src.stage1_detector import LeafDetection, Stage1LeafDetector
from src.stage2_preprocessing import PreprocessedROI, Stage2Preprocessor
from src.stage3_classifier import ClassificationPrediction, Stage3DiseaseClassifier
from src.stage41_unetplusplus import SegmentationOutput, Stage41DamageSegmenter
from src.stage5_severity import SeverityResult, Stage5SeverityEstimator
from src.stage6_remedy import RemedyRecommendation, Stage6RemedyPredictor


@dataclass
class PipelineResult:
    """Complete output of the 6-stage system."""

    input_rgb: np.ndarray
    yolo_annotated_rgb: np.ndarray
    detections: List[LeafDetection]
    preprocessed: PreprocessedROI
    classification: ClassificationPrediction
    segmentation: SegmentationOutput
    severity: SeverityResult
    remedy: RemedyRecommendation


def resolve_device(device_spec: str = "auto") -> str:
    """Resolve best available PyTorch compute device."""
    if device_spec != "auto":
        return device_spec
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class PlantDiseasePipeline:
    """
    Full 6-stage automated plant leaf damage detection and disease identification
    system.
    """

    def __init__(
        self,
        cnn_weights: Optional[Union[str, Path]] = None,
        unet_weights: Optional[Union[str, Path]] = None,
        yolo_weights: Optional[Union[str, Path]] = None,
        deeplab_weights: Optional[Union[str, Path]] = None,
        selective_enhancement: bool = True,
        backbone: str = "cnn",
        device: str = "auto",
    ) -> None:
        self.device = resolve_device(device)

        if cnn_weights is None:
            default_cnn = CHECKPOINTS_DIR / "cnn_classifier.pt"
            if default_cnn.exists():
                cnn_weights = default_cnn

        if unet_weights is None:
            default_unetplusplus = CHECKPOINTS_DIR / "unetplusplus_segmenter.pt"
            if default_unetplusplus.exists():
                unet_weights = default_unetplusplus

        self.stage1 = Stage1LeafDetector(weights_path=yolo_weights)
        self.stage2 = Stage2Preprocessor(
            deeplab_weights=deeplab_weights,
            selective_enhancement=selective_enhancement,
            device=self.device,
        )
        self.stage3 = Stage3DiseaseClassifier(
            class_names=list(CLASSES_7),
            weights_path=cnn_weights,
            backbone=backbone,
            device=self.device,
        )
        self.stage4 = Stage41DamageSegmenter(
            weights_path=unet_weights,
            device=self.device,
        )
        self.stage5 = Stage5SeverityEstimator()
        self.stage6 = Stage6RemedyPredictor()

    def run(
        self,
        image: Union[str, Path, np.ndarray],
        override_class_name: Optional[str] = None,
    ) -> PipelineResult:
        """
        Execute all 6 stages on an input image path or RGB numpy array.
        """
        if isinstance(image, (str, Path)):
            bgr = cv2.imread(str(image))
            if bgr is None:
                raise FileNotFoundError(f"Could not load image at {image}")
            input_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            input_rgb = image.copy()

        # Stage 1: Object Detection (YOLOv8 leaf detection & cropping)
        detections, yolo_annotated = self.stage1.detect_and_crop(input_rgb)
        primary_crop = detections[0].cropped_rgb if detections else input_rgb

        # Stage 2: Data Preprocessing & ROI Selection (DeepLabV3+ background removal)
        preprocessed = self.stage2.process(primary_crop)

        # Stage 3: Disease Categorization (CNN)
        classification = self.stage3.predict(preprocessed.roi_rgb_256)
        if override_class_name is not None:
            classification.class_name = override_class_name
            classification.is_diseased = "healthy" not in override_class_name.lower()

        # Stage 4: Damaged Area Segmentation (96x96 U-Net++ + Otsu ground truth)
        segmentation = self.stage4.segment(
            preprocessed.roi_rgb_96,
            leaf_mask_96=preprocessed.leaf_mask_96,
            is_diseased=classification.is_diseased,
        )

        # Stage 5: Severity Estimation (Edge Detection Thresholding & pixel counting)
        severity = self.stage5.estimate(
            roi_rgb=preprocessed.roi_rgb_96,
            damage_binary_mask=segmentation.binary_mask_96,
            leaf_foreground_mask=preprocessed.leaf_mask_96,
            is_diseased=classification.is_diseased,
        )

        # Stage 6: Remedy Prediction
        remedy = self.stage6.predict(
            disease_name=classification.class_name,
            severity_percentage=severity.severity_percentage,
            severity_grade=severity.severity_grade,
        )

        return PipelineResult(
            input_rgb=input_rgb,
            yolo_annotated_rgb=yolo_annotated,
            detections=detections,
            preprocessed=preprocessed,
            classification=classification,
            segmentation=segmentation,
            severity=severity,
            remedy=remedy,
        )

    @staticmethod
    def save_visualization(
        result: PipelineResult, output_path: Union[str, Path]
    ) -> Path:
        """
        Render and save a 6-stage diagnostic figure.
        """
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, 5, figsize=(18, 4.4))
        fig.suptitle(
            f"6-Stage Plant Leaf Disease & Damage Detection | "
            f"Disease: {result.classification.class_name} ({result.classification.confidence * 100:.1f}%) | "
            f"Severity: {result.severity.severity_percentage:.2f}% ({result.severity.severity_grade})",
            fontsize=12,
            fontweight="bold",
            y=1.04,
        )

        axes[0].imshow(result.yolo_annotated_rgb)
        axes[0].set_title("Stage 1: YOLOv8 Leaf ROI")
        axes[0].axis("off")

        axes[1].imshow(result.preprocessed.roi_rgb_256)
        axes[1].set_title("Stage 2: DeepLabV3+ BG Removed")
        axes[1].axis("off")

        axes[2].imshow(result.preprocessed.roi_rgb_96)
        axes[2].set_title(f"Stage 3: {result.classification.class_name}")
        axes[2].axis("off")

        axes[3].imshow(result.segmentation.binary_mask_96 * 255, cmap="gray", vmin=0, vmax=255)
        axes[3].set_title(
            f"Stage 4: U-Net++ Damage Mask\n(Acc: {result.segmentation.metrics_vs_otsu['accuracy']*100:.1f}%, IoU: {result.segmentation.metrics_vs_otsu['iou']:.2f})"
        )
        axes[3].axis("off")

        # Overlay damaged pixels in bright red on the 96x96 leaf ROI
        overlay = result.preprocessed.roi_rgb_96.copy()
        dmg = result.segmentation.binary_mask_96 > 0
        overlay[dmg] = [255, 45, 45]
        axes[4].imshow(overlay)
        axes[4].set_title(
            f"Stage 5: {result.severity.affected_disease_pixels}/{result.severity.total_leaf_pixels} px "
            f"({result.severity.severity_percentage:.2f}%)"
        )
        axes[4].axis("off")

        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out_path
