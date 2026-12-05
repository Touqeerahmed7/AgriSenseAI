"""Stage 4.1: U-Net++ lesion segmentation and Otsu mask generation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import UNET_CROP_CONFIGS, UNET_INPUT_SIZE


@dataclass
class SegmentationOutput:
    """Output of U-Net++ damaged-area segmentation."""

    prob_map_96: np.ndarray
    binary_mask_96: np.ndarray
    otsu_mask_96: np.ndarray
    metrics_vs_otsu: Dict[str, float]


def generate_otsu_lesion_mask(
    roi_rgb: np.ndarray,
    leaf_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate a binary lesion reference mask from a 96x96 RGB leaf ROI."""
    height, width = roi_rgb.shape[:2]
    if leaf_mask is None:
        leaf_mask = (roi_rgb.sum(axis=2) > 15).astype(np.uint8)
    else:
        leaf_mask = (leaf_mask > 0).astype(np.uint8)

    if int(leaf_mask.sum()) < 10:
        return np.zeros((height, width), dtype=np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    interior_mask = cv2.erode(leaf_mask, kernel, iterations=1)
    if int(interior_mask.sum()) < 10:
        interior_mask = leaf_mask

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    a_channel = lab[:, :, 1]
    b_channel = lab[:, :, 2]
    red = roi_rgb[:, :, 0].astype(np.float32)
    green = roi_rgb[:, :, 1].astype(np.float32)

    lesion_score = (
        1.5 * (a_channel - 115.0)
        + 0.8 * np.maximum(0.0, red - green)
        + 0.25 * np.maximum(0.0, b_channel - 135.0)
    )
    leaf_values = lesion_score[interior_mask > 0]
    min_value = float(np.percentile(leaf_values, 5))
    max_value = float(np.percentile(leaf_values, 99.5))
    if max_value - min_value < 4.0:
        return np.zeros((height, width), dtype=np.uint8)

    scaled = np.clip(
        (lesion_score - min_value) / (max_value - min_value + 1e-6) * 255.0,
        0,
        255,
    ).astype(np.uint8)
    normalized_score = np.zeros((height, width), dtype=np.uint8)
    normalized_score[interior_mask > 0] = scaled[interior_mask > 0]

    leaf_values_uint8 = normalized_score[interior_mask > 0].reshape(-1, 1)
    otsu_threshold, _ = cv2.threshold(
        leaf_values_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    effective_threshold = max(float(otsu_threshold), 125.0)
    lesion_mask = (
        (normalized_score >= effective_threshold) & (interior_mask > 0)
    ).astype(np.uint8)

    specular = (hsv[:, :, 1] < 25) & (hsv[:, :, 2] > 215) & (green > 190)
    lesion_mask[specular] = 0
    return lesion_mask


class DoubleConvBNReLU(nn.Module):
    """Two 3x3 convolution, batch normalization, and ReLU layers."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DamageSegmentationUNetPlusPlus(nn.Module):
    """Nested U-Net++ segmentation model for 96x96 RGB inputs."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1) -> None:
        super().__init__()
        channels = (16, 32, 48, 64, 64, 64, 64)
        self.pool = nn.MaxPool2d(2, 2)
        self.final_pool = nn.MaxPool2d(3, 3)

        self.encoder0 = DoubleConvBNReLU(in_channels, channels[0])
        self.encoder1 = DoubleConvBNReLU(channels[0], channels[1])
        self.encoder2 = DoubleConvBNReLU(channels[1], channels[2])
        self.encoder3 = DoubleConvBNReLU(channels[2], channels[3])
        self.encoder4 = DoubleConvBNReLU(channels[3], channels[4])
        self.encoder5 = DoubleConvBNReLU(channels[4], channels[5])
        self.bridge = DoubleConvBNReLU(channels[5], channels[6])

        self.nested_blocks = nn.ModuleDict()
        for column in range(1, 6):
            for row in range(6 - column):
                input_channels = column * channels[row] + channels[row + 1]
                self.nested_blocks[f"x{row}_{column}"] = DoubleConvBNReLU(
                    input_channels, channels[row]
                )

        self.final_conv = nn.Conv2d(channels[0], out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nodes: Dict[tuple[int, int], torch.Tensor] = {}
        nodes[(0, 0)] = self.encoder0(x)
        nodes[(1, 0)] = self.encoder1(self.pool(nodes[(0, 0)]))
        nodes[(2, 0)] = self.encoder2(self.pool(nodes[(1, 0)]))
        nodes[(3, 0)] = self.encoder3(self.pool(nodes[(2, 0)]))
        nodes[(4, 0)] = self.encoder4(self.pool(nodes[(3, 0)]))
        nodes[(5, 0)] = self.encoder5(self.pool(nodes[(4, 0)]))
        nodes[(6, 0)] = self.bridge(self.final_pool(nodes[(5, 0)]))

        for column in range(1, 6):
            for row in range(6 - column):
                upsampled = F.interpolate(
                    nodes[(row + 1, column - 1)],
                    size=nodes[(row, 0)].shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )
                dense_inputs = [
                    nodes[(row, previous_column)]
                    for previous_column in range(column)
                ]
                dense_inputs.append(upsampled)
                node = self.nested_blocks[f"x{row}_{column}"]
                nodes[(row, column)] = node(torch.cat(dense_inputs, dim=1))

        return self.sigmoid(self.final_conv(nodes[(0, 5)]))


def compute_segmentation_metrics(
    pred_probs: Union[torch.Tensor, np.ndarray],
    target_mask: Union[torch.Tensor, np.ndarray],
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> Dict[str, float]:
    """Compute pixel accuracy, IoU, Dice, BCE, precision, and recall."""
    if isinstance(pred_probs, torch.Tensor):
        probs = pred_probs.detach().cpu().numpy().astype(np.float32)
    else:
        probs = pred_probs.astype(np.float32)

    if isinstance(target_mask, torch.Tensor):
        targets = target_mask.detach().cpu().numpy().astype(np.float32)
    else:
        targets = target_mask.astype(np.float32)

    probs = probs.reshape(-1)
    targets = (targets.reshape(-1) > 0.5).astype(np.float32)
    clipped_probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
    bce_loss = -float(
        np.mean(
            targets * np.log(clipped_probs)
            + (1.0 - targets) * np.log(1.0 - clipped_probs)
        )
    )
    predictions = (probs >= threshold).astype(np.float32)
    true_positive = float(np.sum((predictions == 1.0) & (targets == 1.0)))
    true_negative = float(np.sum((predictions == 0.0) & (targets == 0.0)))
    false_positive = float(np.sum((predictions == 1.0) & (targets == 0.0)))
    false_negative = float(np.sum((predictions == 0.0) & (targets == 1.0)))
    total = true_positive + true_negative + false_positive + false_negative
    accuracy = (true_positive + true_negative) / max(total, 1.0)

    if true_positive + false_positive + false_negative == 0:
        iou = dice = precision = recall = 1.0
        macro_precision = macro_f1 = 1.0
    else:
        iou = true_positive / (true_positive + false_positive + false_negative + eps)
        dice = (2.0 * true_positive) / (
            2.0 * true_positive + false_positive + false_negative + eps
        )
        precision = (
            true_positive / (true_positive + false_positive + eps)
            if true_positive + false_positive > 0
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative + eps)
            if true_positive + false_negative > 0
            else 0.0
        )
        negative_precision = (
            true_negative / (true_negative + false_negative + eps)
            if true_negative + false_negative > 0
            else 0.0
        )
        negative_recall = (
            true_negative / (true_negative + false_positive + eps)
            if true_negative + false_positive > 0
            else 0.0
        )
        negative_f1 = (
            2.0 * negative_precision * negative_recall
            / (negative_precision + negative_recall)
            if negative_precision + negative_recall > 0
            else 0.0
        )
        macro_precision = (precision + negative_precision) / 2.0
        macro_f1 = (dice + negative_f1) / 2.0

    return {
        "accuracy": round(float(accuracy), 4),
        "pixel_accuracy": round(float(accuracy), 4),
        "iou": round(float(iou), 4),
        "segmentation_iou": round(float(iou), 4),
        "dice_coef": round(float(dice), 4),
        "dice": round(float(dice), 4),
        "loss": round(float(bce_loss), 6),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "macro_precision": round(float(macro_precision), 4),
        "macro_f1": round(float(macro_f1), 4),
    }


def select_segmentation_threshold(
    pred_probs: Union[torch.Tensor, np.ndarray],
    target_mask: Union[torch.Tensor, np.ndarray],
    baseline_threshold: float = 0.5,
) -> Tuple[float, Dict[str, float]]:
    """Choose the best Dice threshold without lowering baseline pixel accuracy."""
    baseline_metrics = compute_segmentation_metrics(
        pred_probs, target_mask, threshold=baseline_threshold
    )
    best_threshold = baseline_threshold
    best_metrics = baseline_metrics

    for candidate in np.linspace(0.1, 0.9, 81):
        threshold = float(candidate)
        metrics = compute_segmentation_metrics(
            pred_probs, target_mask, threshold=threshold
        )
        if metrics["accuracy"] < baseline_metrics["accuracy"]:
            continue
        if metrics["dice_coef"] > best_metrics["dice_coef"] or (
            metrics["dice_coef"] == best_metrics["dice_coef"]
            and abs(threshold - baseline_threshold)
            < abs(best_threshold - baseline_threshold)
        ):
            best_threshold = threshold
            best_metrics = metrics

    return best_threshold, best_metrics


class Stage41DamageSegmenter:
    """U-Net++ inference wrapper with Otsu fallback behavior."""

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        threshold: Optional[float] = None,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.threshold = 0.5 if threshold is None else threshold
        self.model = DamageSegmentationUNetPlusPlus().to(self.device)
        self.has_trained_weights = False

        if weights_path is not None and Path(weights_path).exists():
            state = torch.load(weights_path, map_location=self.device)
            if isinstance(state, dict) and "model_state_dict" in state:
                self.model.load_state_dict(state["model_state_dict"])
                if threshold is None and "threshold" in state:
                    self.threshold = float(state["threshold"])
            else:
                self.model.load_state_dict(state)
            self.has_trained_weights = True
        self.model.eval()

    def segment(
        self,
        roi_rgb_96: np.ndarray,
        leaf_mask_96: Optional[np.ndarray] = None,
        is_diseased: bool = True,
    ) -> SegmentationOutput:
        """Segment lesions in a 96x96 leaf ROI."""
        if roi_rgb_96.shape[:2] != UNET_INPUT_SIZE:
            roi_rgb_96 = cv2.resize(
                roi_rgb_96, UNET_INPUT_SIZE, interpolation=cv2.INTER_AREA
            )
        if leaf_mask_96 is not None and leaf_mask_96.shape[:2] != UNET_INPUT_SIZE:
            leaf_mask_96 = cv2.resize(
                leaf_mask_96, UNET_INPUT_SIZE, interpolation=cv2.INTER_NEAREST
            )

        otsu_mask = generate_otsu_lesion_mask(roi_rgb_96, leaf_mask_96)
        if not is_diseased:
            otsu_mask = np.zeros_like(otsu_mask)

        tensor = (
            torch.from_numpy(roi_rgb_96)
            .permute(2, 0, 1)
            .float()
            .div(255.0)
            .unsqueeze(0)
            .to(self.device)
        )
        with torch.no_grad():
            model_prob = self.model(tensor)[0, 0].cpu().numpy()

        if self.has_trained_weights:
            prob_map = model_prob
        else:
            prob_map = 0.85 * otsu_mask.astype(np.float32) + 0.15 * model_prob

        if leaf_mask_96 is not None:
            prob_map = prob_map * (leaf_mask_96 > 0).astype(np.float32)
        if not is_diseased:
            prob_map = np.zeros_like(prob_map)

        binary_mask = (prob_map >= self.threshold).astype(np.uint8)
        metrics = compute_segmentation_metrics(prob_map, otsu_mask, self.threshold)
        return SegmentationOutput(
            prob_map_96=prob_map,
            binary_mask_96=binary_mask,
            otsu_mask_96=otsu_mask,
            metrics_vs_otsu=metrics,
        )


def train_unetplusplus(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    epochs: int = 50,
    lr: float = 1e-3,
    crop_name: Optional[str] = None,
    use_crop_specific_lr: bool = False,
    device: str = "cpu",
    save_path: Optional[Union[str, Path]] = None,
) -> Dict[str, List[Dict[str, float]]]:
    """Train U-Net++ using the same combined BCE and soft Dice loss."""
    if use_crop_specific_lr and crop_name in UNET_CROP_CONFIGS:
        lr = float(UNET_CROP_CONFIGS[crop_name]["lr"])

    dev = torch.device(device)
    model = model.to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bce_fn = nn.BCELoss()
    history: Dict[str, List[Dict[str, float]]] = {"train": [], "val": []}
    best_iou = -1.0

    for _ in range(1, epochs + 1):
        model.train()
        all_probs: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []
        for images, masks in train_loader:
            images = images.to(dev)
            masks = masks.to(dev).float()
            if masks.ndim == 3:
                masks = masks.unsqueeze(1)

            optimizer.zero_grad()
            predictions = model(images)
            bce = bce_fn(predictions, masks)
            intersection = (predictions * masks).sum()
            dice_loss = 1.0 - (2.0 * intersection + 1e-6) / (
                predictions.sum() + masks.sum() + 1e-6
            )
            loss = 0.5 * bce + 0.5 * dice_loss
            loss.backward()
            optimizer.step()
            all_probs.append(predictions.detach().cpu().numpy())
            all_targets.append(masks.detach().cpu().numpy())

        train_metrics = compute_segmentation_metrics(
            np.concatenate(all_probs, axis=0),
            np.concatenate(all_targets, axis=0),
        )
        history["train"].append(train_metrics)

        val_metrics: Optional[Dict[str, float]] = None
        if val_loader is not None:
            model.eval()
            val_probs: List[np.ndarray] = []
            val_targets: List[np.ndarray] = []
            with torch.no_grad():
                for images, masks in val_loader:
                    images = images.to(dev)
                    masks = masks.to(dev).float()
                    if masks.ndim == 3:
                        masks = masks.unsqueeze(1)
                    predictions = model(images)
                    val_probs.append(predictions.cpu().numpy())
                    val_targets.append(masks.cpu().numpy())

            val_metrics = compute_segmentation_metrics(
                np.concatenate(val_probs, axis=0),
                np.concatenate(val_targets, axis=0),
            )
            history["val"].append(val_metrics)
            current_iou = val_metrics["iou"]
        else:
            current_iou = train_metrics["iou"]

        if save_path is not None and current_iou >= best_iou:
            best_iou = current_iou
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "metrics": val_metrics or train_metrics,
                    "train_metrics": train_metrics,
                    "validation_metrics": val_metrics,
                },
                save_path,
            )

    return history
