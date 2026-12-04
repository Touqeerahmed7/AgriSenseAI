"""
Stage 5: Severity Estimation via Edge Detection Thresholding and Pixel Counting.

Severity formula:
    Percentage of Affected Area = (Affected Disease Area / Total Leaf Area) * 100
"""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class SeverityResult:
    """Output of Stage 5 Severity Estimation."""

    total_leaf_pixels: int
    affected_disease_pixels: int
    healthy_leaf_pixels: int
    severity_percentage: float
    severity_grade: str
    edge_contour_mask: np.ndarray


def estimate_leaf_area_via_edge_thresholding(roi_rgb: np.ndarray) -> np.ndarray:
    """
    Estimate the binary total leaf mask using Edge Detection Thresholding
    (Canny edge detection + intensity thresholding + morphological contour fill).
    """
    gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
    # Non-black ROI foreground pixels
    _, thresh_mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    # Canny edge detection to capture crisp leaf boundary
    edges = cv2.Canny(gray, threshold1=30, threshold2=100)
    combined = cv2.bitwise_or(thresh_mask, edges)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filled_mask = np.zeros_like(gray, dtype=np.uint8)
    if contours:
        cv2.drawContours(filled_mask, contours, -1, 1, thickness=cv2.FILLED)
    else:
        filled_mask = (thresh_mask > 0).astype(np.uint8)

    if int(filled_mask.sum()) == 0:
        filled_mask.fill(1)

    return filled_mask


def calculate_severity_percentage(
    affected_disease_pixels: int, total_leaf_pixels: int
) -> float:
    """
    Compute leaf damage severity percentage:
        Percentage of Affected Area = (Affected Disease Area / Total Leaf Area) * 100
    """
    if total_leaf_pixels <= 0:
        return 0.0
    pct = (float(affected_disease_pixels) / float(total_leaf_pixels)) * 100.0
    return round(float(np.clip(pct, 0.0, 100.0)), 2)


def classify_severity_grade(severity_pct: float, is_diseased: bool = True) -> str:
    """
    Categorize severity percentage into agricultural harm grades
    (Healthy, Mild, Medium, Severe).
    """
    if not is_diseased or severity_pct <= 0.5:
        return "Healthy"
    if severity_pct < 20.0:
        return "Mild"
    if severity_pct < 50.0:
        return "Medium"
    return "Severe"


class Stage5SeverityEstimator:
    """
    Computes total leaf area (pixels), affected disease area (pixels), and
    percentage of affected area using Edge Detection Thresholding and pixel
    counting.
    """

    def estimate(
        self,
        roi_rgb: np.ndarray,
        damage_binary_mask: np.ndarray,
        leaf_foreground_mask: Optional[np.ndarray] = None,
        is_diseased: bool = True,
    ) -> SeverityResult:
        """
        Compute pixel counts and severity percentage at the segmentation resolution.
        """
        target_h, target_w = damage_binary_mask.shape[:2]
        if roi_rgb.shape[:2] != (target_h, target_w):
            roi_resized = cv2.resize(
                roi_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA
            )
        else:
            roi_resized = roi_rgb

        edge_mask = estimate_leaf_area_via_edge_thresholding(roi_resized)

        if leaf_foreground_mask is not None:
            if leaf_foreground_mask.shape[:2] != (target_h, target_w):
                lf_mask = cv2.resize(
                    leaf_foreground_mask,
                    (target_w, target_h),
                    interpolation=cv2.INTER_NEAREST,
                )
            else:
                lf_mask = leaf_foreground_mask
            leaf_mask = ((lf_mask > 0) | (edge_mask > 0)).astype(np.uint8)
        else:
            leaf_mask = edge_mask

        damage_mask = ((damage_binary_mask > 0) & (leaf_mask > 0)).astype(np.uint8)
        if not is_diseased:
            damage_mask = np.zeros_like(damage_mask)

        total_leaf_pixels = int(np.sum(leaf_mask > 0))
        affected_pixels = int(np.sum(damage_mask > 0))
        # Ensure affected_pixels never exceeds total_leaf_pixels
        affected_pixels = min(affected_pixels, total_leaf_pixels)
        healthy_pixels = max(0, total_leaf_pixels - affected_pixels)

        severity_pct = calculate_severity_percentage(
            affected_pixels, total_leaf_pixels
        )
        grade = classify_severity_grade(severity_pct, is_diseased=is_diseased)

        return SeverityResult(
            total_leaf_pixels=total_leaf_pixels,
            affected_disease_pixels=affected_pixels,
            healthy_leaf_pixels=healthy_pixels,
            severity_percentage=severity_pct,
            severity_grade=grade,
            edge_contour_mask=leaf_mask,
        )
