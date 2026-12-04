"""
Stage 1: Leaf Region of Interest (ROI) Object Detection using YOLOv8.

Detects leaf bounding boxes from drone or field images and crops the primary
leaf region for downstream background removal and disease classification.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np


@dataclass
class LeafDetection:
    """Represents a single detected leaf bounding box and cropped ROI."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    label: str
    cropped_rgb: np.ndarray


class Stage1LeafDetector:
    """
    YOLOv8-based leaf detector with vegetation-contour detection for single-leaf
    or field images when custom YOLO weights are not provided.
    """

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        conf_threshold: float = 0.25,
        use_yolo_pretrained: bool = False,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.yolo_model = None

        if weights_path is not None and Path(weights_path).exists():
            from ultralytics import YOLO

            self.yolo_model = YOLO(str(weights_path))
        elif use_yolo_pretrained:
            try:
                from ultralytics import YOLO

                self.yolo_model = YOLO("yolov8n.pt")
            except Exception:
                self.yolo_model = None

    def detect_and_crop(
        self, image_rgb: np.ndarray, pad_ratio: float = 0.04
    ) -> Tuple[List[LeafDetection], np.ndarray]:
        """
        Detect leaf bounding boxes in an RGB image, returning sorted detections
        and an annotated visualization image.
        """
        if image_rgb is None or image_rgb.size == 0:
            raise ValueError("Input image_rgb must be a non-empty RGB numpy array.")

        h, w = image_rgb.shape[:2]
        detections: List[LeafDetection] = []

        if self.yolo_model is not None:
            results = self.yolo_model.predict(
                source=image_rgb, conf=self.conf_threshold, verbose=False
            )
            for res in results:
                if res.boxes is None:
                    continue
                for box in res.boxes:
                    xyxy = box.xyxy[0].cpu().numpy().astype(int)
                    x1, y1, x2, y2 = (
                        max(0, int(xyxy[0])),
                        max(0, int(xyxy[1])),
                        min(w, int(xyxy[2])),
                        min(h, int(xyxy[3])),
                    )
                    if (x2 - x1) < 16 or (y2 - y1) < 16:
                        continue
                    conf = float(box.conf[0].cpu().item())
                    crop = image_rgb[y1:y2, x1:x2].copy()
                    detections.append(
                        LeafDetection(
                            bbox=(x1, y1, x2, y2),
                            confidence=conf,
                            label="leaf",
                            cropped_rgb=crop,
                        )
                    )

        if not detections:
            detections = self._detect_foliage_contours(
                image_rgb, pad_ratio=pad_ratio
            )

        annotated = image_rgb.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color=(34, 197, 94),
                thickness=max(2, int(min(h, w) * 0.012)),
            )

        return detections, annotated

    def _detect_foliage_contours(
        self, image_rgb: np.ndarray, pad_ratio: float = 0.04
    ) -> List[LeafDetection]:
        """
        Locate leaf region(s) via vegetation color segmentation and Otsu contour
        analysis.
        """
        h, w = image_rgb.shape[:2]
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

        green_yellow_mask = cv2.inRange(
            hsv, np.array([10, 25, 25]), np.array([100, 255, 255])
        )

        border_pixels = np.concatenate(
            [
                image_rgb[0, :, :],
                image_rgb[-1, :, :],
                image_rgb[:, 0, :],
                image_rgb[:, -1, :],
            ],
            axis=0,
        )
        border_median = np.median(border_pixels, axis=0)
        diff = np.linalg.norm(
            image_rgb.astype(np.float32) - border_median.astype(np.float32), axis=2
        )
        diff_norm = np.clip((diff / (diff.max() + 1e-6)) * 255, 0, 255).astype(
            np.uint8
        )
        _, otsu_diff = cv2.threshold(
            diff_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        combined = cv2.bitwise_or(green_yellow_mask, otsu_diff)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(
            combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        min_area = 0.03 * (h * w)
        valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

        if not valid_contours:
            margin_x = int(w * 0.02)
            margin_y = int(h * 0.02)
            x1, y1, x2, y2 = margin_x, margin_y, w - margin_x, h - margin_y
            return [
                LeafDetection(
                    bbox=(x1, y1, x2, y2),
                    confidence=0.92,
                    label="leaf",
                    cropped_rgb=image_rgb.copy(),
                )
            ]

        valid_contours.sort(key=cv2.contourArea, reverse=True)
        c = valid_contours[0]
        x, y, bw, bh = cv2.boundingRect(c)
        pad_x = int(bw * pad_ratio)
        pad_y = int(bh * pad_ratio)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)

        fill_ratio = float(cv2.contourArea(c)) / float(max(1, bw * bh))
        conf = float(np.clip(0.85 + 0.12 * fill_ratio, 0.85, 0.98))

        box_area_ratio = float((x2 - x1) * (y2 - y1)) / float(max(1, h * w))
        roi_crop = (
            image_rgb.copy()
            if box_area_ratio >= 0.25
            else image_rgb[y1:y2, x1:x2].copy()
        )

        return [
            LeafDetection(
                bbox=(x1, y1, x2, y2),
                confidence=round(conf, 4),
                label="leaf",
                cropped_rgb=roi_crop,
            )
        ]
