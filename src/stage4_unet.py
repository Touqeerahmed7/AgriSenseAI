# """
# Stage 4: Damaged Leaf Area Semantic Segmentation using U-Net and Otsu Mask Generation.

# Key components:
# 1. Self-generated ground-truth lesion masks via Otsu's thresholding:
#    - Healthy leaf & background pixels -> 0 (black)
#    - Damaged / diseased lesion pixels -> 1 (white)
# 2. 6-Stage Encoder-Decoder U-Net Architecture:
#    - Input: 96 x 96 x 3 RGB image
#    - Encoder blocks: 2 x (Conv3x3 + BatchNorm + ReLU) + MaxPool
#      Filter progression: 16 -> 32 -> 48 -> 64 -> 64 -> 64 (spatial: 48 -> 24 -> 12 -> 6 -> 3 -> 1)
#    - Bridge block: 2 x (Conv3x3 + BatchNorm + ReLU) at 1x1x64
#    - Decoder blocks: Bilinear upsampling + skip connections + 2 x (Conv3x3 + BN + ReLU)
#      Filter progression: 64 -> 64 -> 48 -> 32 -> 16 -> 16 (spatial up to 96x96x16)
#    - Output layer: 1x1 Conv + Sigmoid -> 96 x 96 x 1 binary lesion probability map.
# """

# from dataclasses import dataclass
# from pathlib import Path
# from typing import Dict, List, Optional, Union

# import cv2
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import DataLoader

# from src.config import UNET_CROP_CONFIGS, UNET_INPUT_SIZE


# @dataclass
# class SegmentationOutput:
#     """Output of Stage 4 U-Net Damaged Area Segmentation."""

#     prob_map_96: np.ndarray       # Float32 probability map (96, 96) in [0, 1]
#     binary_mask_96: np.ndarray    # Binary mask (96, 96) uint8 in {0, 1}
#     otsu_mask_96: np.ndarray      # Otsu reference mask (96, 96) in {0, 1}
#     metrics_vs_otsu: Dict[str, float]


# def generate_otsu_lesion_mask(
#     roi_rgb: np.ndarray,
#     leaf_mask: Optional[np.ndarray] = None,
# ) -> np.ndarray:
#     """
#     Generate pixel-level binary lesion mask using Otsu's thresholding:
#     - Healthy leaf pixels and background -> 0 (black)
#     - Damaged / diseased pixels -> 1 (white)
#     """
#     h, w = roi_rgb.shape[:2]
#     if leaf_mask is None:
#         leaf_mask = (roi_rgb.sum(axis=2) > 15).astype(np.uint8)
#     else:
#         leaf_mask = (leaf_mask > 0).astype(np.uint8)

#     if int(leaf_mask.sum()) < 10:
#         return np.zeros((h, w), dtype=np.uint8)

#     kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
#     interior_mask = cv2.erode(leaf_mask, kernel_erode, iterations=1)
#     if int(interior_mask.sum()) < 10:
#         interior_mask = leaf_mask

#     lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
#     hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

#     a_channel = lab[:, :, 1]
#     b_channel = lab[:, :, 2]
#     r = roi_rgb[:, :, 0].astype(np.float32)
#     g = roi_rgb[:, :, 1].astype(np.float32)

#     lesion_score = (
#         1.5 * (a_channel - 115.0)
#         + 0.8 * np.maximum(0.0, r - g)
#         + 0.25 * np.maximum(0.0, b_channel - 135.0)
#     )
#     leaf_vals = lesion_score[interior_mask > 0]
#     min_v = float(np.percentile(leaf_vals, 5))
#     max_v = float(np.percentile(leaf_vals, 99.5))

#     if (max_v - min_v) < 4.0:
#         return np.zeros((h, w), dtype=np.uint8)

#     norm_score = np.zeros((h, w), dtype=np.uint8)
#     scaled = np.clip(
#         (lesion_score - min_v) / (max_v - min_v + 1e-6) * 255.0, 0, 255
#     ).astype(np.uint8)
#     norm_score[interior_mask > 0] = scaled[interior_mask > 0]

#     leaf_uint8 = norm_score[interior_mask > 0].reshape(-1, 1)
#     otsu_thresh, _ = cv2.threshold(
#         leaf_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
#     )
#     effective_thresh = max(float(otsu_thresh), 125.0)

#     lesion_mask = (
#         (norm_score >= effective_thresh) & (interior_mask > 0)
#     ).astype(np.uint8)

#     specular = (hsv[:, :, 1] < 25) & (hsv[:, :, 2] > 215) & (g > 190)
#     lesion_mask[specular] = 0

#     return lesion_mask


# class DoubleConvBNReLU(nn.Module):
#     """
#     2(conv + BN + ReLU) convolutional block with 3x3 kernels and 'same' padding.
#     """

#     def __init__(self, in_ch: int, out_ch: int) -> None:
#         super().__init__()
#         self.block = nn.Sequential(
#             nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
#             nn.BatchNorm2d(out_ch),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
#             nn.BatchNorm2d(out_ch),
#             nn.ReLU(inplace=True),
#         )

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         return self.block(x)


# class DamageSegmentationUNet(nn.Module):
#     """
#     U-Net architecture for pixel-level damaged leaf area segmentation.
#     Input: (B, 3, 96, 96) -> Bottleneck: (B, 64, 1, 1) -> Output: (B, 1, 96, 96)
#     """

#     def __init__(self, in_channels: int = 3, out_channels: int = 1) -> None:
#         super().__init__()

#         self.enc1 = DoubleConvBNReLU(in_channels, 16)
#         self.pool1 = nn.MaxPool2d(2, 2)  # -> 48x48x16

#         self.enc2 = DoubleConvBNReLU(16, 32)
#         self.pool2 = nn.MaxPool2d(2, 2)  # -> 24x24x32

#         self.enc3 = DoubleConvBNReLU(32, 48)
#         self.pool3 = nn.MaxPool2d(2, 2)  # -> 12x12x48

#         self.enc4 = DoubleConvBNReLU(48, 64)
#         self.pool4 = nn.MaxPool2d(2, 2)  # -> 6x6x64

#         self.enc5 = DoubleConvBNReLU(64, 64)
#         self.pool5 = nn.MaxPool2d(2, 2)  # -> 3x3x64

#         self.enc6 = DoubleConvBNReLU(64, 64)
#         self.pool6 = nn.MaxPool2d(3, 3)  # -> 1x1x64

#         self.bridge = DoubleConvBNReLU(64, 64)

#         self.dec6 = DoubleConvBNReLU(64 + 64, 64)
#         self.dec5 = DoubleConvBNReLU(64 + 64, 64)
#         self.dec4 = DoubleConvBNReLU(64 + 64, 48)
#         self.dec3 = DoubleConvBNReLU(48 + 48, 32)
#         self.dec2 = DoubleConvBNReLU(32 + 32, 16)
#         self.dec1 = DoubleConvBNReLU(16 + 16, 16)

#         self.final_conv = nn.Conv2d(16, out_channels, kernel_size=1)
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         s1 = self.enc1(x)
#         p1 = self.pool1(s1)

#         s2 = self.enc2(p1)
#         p2 = self.pool2(s2)

#         s3 = self.enc3(p2)
#         p3 = self.pool3(s3)

#         s4 = self.enc4(p3)
#         p4 = self.pool4(s4)

#         s5 = self.enc5(p4)
#         p5 = self.pool5(s5)

#         s6 = self.enc6(p5)
#         p6 = self.pool6(s6)

#         b = self.bridge(p6)

#         d6 = F.interpolate(b, size=s6.shape[2:], mode="bilinear", align_corners=False)
#         d6 = self.dec6(torch.cat([d6, s6], dim=1))

#         d5 = F.interpolate(d6, size=s5.shape[2:], mode="bilinear", align_corners=False)
#         d5 = self.dec5(torch.cat([d5, s5], dim=1))

#         d4 = F.interpolate(d5, size=s4.shape[2:], mode="bilinear", align_corners=False)
#         d4 = self.dec4(torch.cat([d4, s4], dim=1))

#         d3 = F.interpolate(d4, size=s3.shape[2:], mode="bilinear", align_corners=False)
#         d3 = self.dec3(torch.cat([d3, s3], dim=1))

#         d2 = F.interpolate(d3, size=s2.shape[2:], mode="bilinear", align_corners=False)
#         d2 = self.dec2(torch.cat([d2, s2], dim=1))

#         d1 = F.interpolate(d2, size=s1.shape[2:], mode="bilinear", align_corners=False)
#         d1 = self.dec1(torch.cat([d1, s1], dim=1))

#         out = self.sigmoid(self.final_conv(d1))
#         return out


# def compute_segmentation_metrics(
#     pred_probs: Union[torch.Tensor, np.ndarray],
#     target_mask: Union[torch.Tensor, np.ndarray],
#     threshold: float = 0.5,
#     eps: float = 1e-7,
# ) -> Dict[str, float]:
#     """
#     Compute pixel-level segmentation metrics:
#     - loss (binary cross-entropy)
#     - accuracy
#     - iou (Intersection over Union)
#     - dice_coef (Dice similarity coefficient)
#     - precision
#     - recall
#     """
#     if isinstance(pred_probs, torch.Tensor):
#         probs = pred_probs.detach().cpu().numpy().astype(np.float32)
#     else:
#         probs = pred_probs.astype(np.float32)

#     if isinstance(target_mask, torch.Tensor):
#         targets = target_mask.detach().cpu().numpy().astype(np.float32)
#     else:
#         targets = target_mask.astype(np.float32)

#     probs = probs.reshape(-1)
#     targets = (targets.reshape(-1) > 0.5).astype(np.float32)

#     probs_clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
#     bce_loss = -float(
#         np.mean(
#             targets * np.log(probs_clipped)
#             + (1.0 - targets) * np.log(1.0 - probs_clipped)
#         )
#     )

#     preds = (probs >= threshold).astype(np.float32)

#     tp = float(np.sum((preds == 1.0) & (targets == 1.0)))
#     tn = float(np.sum((preds == 0.0) & (targets == 0.0)))
#     fp = float(np.sum((preds == 1.0) & (targets == 0.0)))
#     fn = float(np.sum((preds == 0.0) & (targets == 1.0)))

#     total = tp + tn + fp + fn
#     accuracy = (tp + tn) / max(total, 1.0)

#     if (tp + fp + fn) == 0:
#         iou = 1.0
#         dice = 1.0
#         precision = 1.0
#         recall = 1.0
#     else:
#         iou = tp / (tp + fp + fn + eps)
#         dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
#         precision = tp / (tp + fp + eps) if (tp + fp) > 0 else 0.0
#         recall = tp / (tp + fn + eps) if (tp + fn) > 0 else 0.0

#     return {
#         "accuracy": round(float(accuracy), 4),
#         "iou": round(float(iou), 4),
#         "dice_coef": round(float(dice), 4),
#         "loss": round(float(bce_loss), 6),
#         "precision": round(float(precision), 4),
#         "recall": round(float(recall), 4),
#     }


# class Stage4DamageSegmenter:
#     """
#     Wrapper for Stage 4 U-Net lesion segmentation and Otsu mask generation.
#     """

#     def __init__(
#         self,
#         weights_path: Optional[Union[str, Path]] = None,
#         threshold: float = 0.5,
#         device: str = "cpu",
#     ) -> None:
#         self.device = torch.device(device)
#         self.threshold = threshold
#         self.model = DamageSegmentationUNet().to(self.device)
#         self.has_trained_weights = False

#         if weights_path is not None and Path(weights_path).exists():
#             state = torch.load(weights_path, map_location=self.device)
#             if isinstance(state, dict) and "model_state_dict" in state:
#                 self.model.load_state_dict(state["model_state_dict"])
#             else:
#                 self.model.load_state_dict(state)
#             self.has_trained_weights = True
#         self.model.eval()

#     def segment(
#         self,
#         roi_rgb_96: np.ndarray,
#         leaf_mask_96: Optional[np.ndarray] = None,
#         is_diseased: bool = True,
#     ) -> SegmentationOutput:
#         """
#         Segment damaged pixels on a 96x96 leaf ROI image.
#         """
#         if roi_rgb_96.shape[:2] != UNET_INPUT_SIZE:
#             roi_rgb_96 = cv2.resize(
#                 roi_rgb_96, UNET_INPUT_SIZE, interpolation=cv2.INTER_AREA
#             )
#         if leaf_mask_96 is not None and leaf_mask_96.shape[:2] != UNET_INPUT_SIZE:
#             leaf_mask_96 = cv2.resize(
#                 leaf_mask_96, UNET_INPUT_SIZE, interpolation=cv2.INTER_NEAREST
#             )

#         otsu_mask = generate_otsu_lesion_mask(roi_rgb_96, leaf_mask_96)
#         if not is_diseased:
#             otsu_mask = np.zeros_like(otsu_mask)

#         tensor = (
#             torch.from_numpy(roi_rgb_96)
#             .permute(2, 0, 1)
#             .float()
#             .div(255.0)
#             .unsqueeze(0)
#             .to(self.device)
#         )
#         with torch.no_grad():
#             unet_prob = self.model(tensor)[0, 0].cpu().numpy()

#         if self.has_trained_weights:
#             prob_map = unet_prob
#         else:
#             prob_map = 0.85 * otsu_mask.astype(np.float32) + 0.15 * unet_prob

#         if leaf_mask_96 is not None:
#             prob_map = prob_map * (leaf_mask_96 > 0).astype(np.float32)

#         if not is_diseased:
#             prob_map = np.zeros_like(prob_map)

#         binary_mask = (prob_map >= self.threshold).astype(np.uint8)
#         metrics = compute_segmentation_metrics(prob_map, otsu_mask, self.threshold)

#         return SegmentationOutput(
#             prob_map_96=prob_map,
#             binary_mask_96=binary_mask,
#             otsu_mask_96=otsu_mask,
#             metrics_vs_otsu=metrics,
#         )


# def train_unet(
#     model: nn.Module,
#     train_loader: DataLoader,
#     val_loader: Optional[DataLoader] = None,
#     epochs: int = 50,
#     lr: float = 1e-3,
#     crop_name: Optional[str] = None,
#     use_crop_specific_lr: bool = False,
#     device: str = "cpu",
#     save_path: Optional[Union[str, Path]] = None,
# ) -> Dict[str, List[Dict[str, float]]]:
#     """
#     Train the DamageSegmentationUNet using combined BCE + soft Dice loss.
#     """
#     if use_crop_specific_lr and crop_name in UNET_CROP_CONFIGS:
#         lr = float(UNET_CROP_CONFIGS[crop_name]["lr"])

#     dev = torch.device(device)
#     model = model.to(dev)
#     optimizer = torch.optim.Adam(model.parameters(), lr=lr)
#     bce_fn = nn.BCELoss()

#     history: Dict[str, List[Dict[str, float]]] = {"train": [], "val": []}
#     best_iou = -1.0

#     for _epoch in range(1, epochs + 1):
#         model.train()
#         all_probs: List[np.ndarray] = []
#         all_targets: List[np.ndarray] = []

#         for images, masks in train_loader:
#             images = images.to(dev)
#             masks = masks.to(dev).float()
#             if masks.ndim == 3:
#                 masks = masks.unsqueeze(1)

#             optimizer.zero_grad()
#             preds = model(images)

#             bce = bce_fn(preds, masks)
#             inter = (preds * masks).sum()
#             dice_loss = 1.0 - (2.0 * inter + 1e-6) / (
#                 preds.sum() + masks.sum() + 1e-6
#             )
#             loss = 0.5 * bce + 0.5 * dice_loss
#             loss.backward()
#             optimizer.step()

#             all_probs.append(preds.detach().cpu().numpy())
#             all_targets.append(masks.detach().cpu().numpy())

#         train_metrics = compute_segmentation_metrics(
#             np.concatenate(all_probs, axis=0),
#             np.concatenate(all_targets, axis=0),
#         )
#         history["train"].append(train_metrics)

#         if val_loader is not None:
#             model.eval()
#             val_probs: List[np.ndarray] = []
#             val_targets: List[np.ndarray] = []
#             with torch.no_grad():
#                 for images, masks in val_loader:
#                     images = images.to(dev)
#                     masks = masks.to(dev).float()
#                     if masks.ndim == 3:
#                         masks = masks.unsqueeze(1)
#                     preds = model(images)
#                     val_probs.append(preds.cpu().numpy())
#                     val_targets.append(masks.cpu().numpy())

#             val_metrics = compute_segmentation_metrics(
#                 np.concatenate(val_probs, axis=0),
#                 np.concatenate(val_targets, axis=0),
#             )
#             history["val"].append(val_metrics)
#             cur_iou = val_metrics["iou"]
#         else:
#             cur_iou = train_metrics["iou"]

#         if save_path is not None and cur_iou >= best_iou:
#             best_iou = cur_iou
#             Path(save_path).parent.mkdir(parents=True, exist_ok=True)
#             torch.save(
#                 {
#                     "model_state_dict": model.state_dict(),
#                     "metrics": train_metrics,
#                 },
#                 save_path,
#             )

#     return history
