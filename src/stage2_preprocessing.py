"""
Stage 2: Shadow-Robust Data Preprocessing, Selective Image Enhancement, and
Region of Interest (ROI) Selection.

Performs:
1. Image resizing (256x256 for disease classification, 96x96 for U-Net++ segmentation)
2. Edge-preserving bilateral noise cancellation
3. Optional leaf foreground segmentation via torchvision DeepLabV3 with a ResNet-50 backbone
   combined with OpenCV CIE LAB/HSV chromatic border-distance refinement
4. Shadow and uneven illumination detection within the segmented leaf (separating
   cast shadows from dark necrotic disease lesions via chromatic invariance)
5. Selective (localized) image enhancement applied only to shadowed/unevenly lit
   leaf regions rather than modifying the entire image uniformly.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50


@dataclass
class PreprocessedROI:
    """Output of Stage 2 shadow-robust preprocessing and background removal."""

    resized_rgb: np.ndarray        # Resized original image (256x256x3)
    denoised_rgb: np.ndarray       # Noise-cancelled image (256x256x3)
    enhanced_rgb: np.ndarray       # Selectively enhanced leaf image (256x256x3)
    roi_rgb_256: np.ndarray        # Background-removed leaf at 256x256x3 (for Classifier)
    roi_rgb_96: np.ndarray         # Background-removed leaf at 96x96x3 (for U-Net++)
    leaf_mask_256: np.ndarray      # Binary leaf foreground mask at 256x256 (uint8 0/1)
    leaf_mask_96: np.ndarray       # Binary leaf foreground mask at 96x96 (uint8 0/1)
    shadow_mask_256: np.ndarray = field(
        default_factory=lambda: np.zeros((256, 256), dtype=np.uint8)
    )                              # Binary detected shadow mask inside leaf (uint8 0/1)
    illumination_map_256: np.ndarray = field(
        default_factory=lambda: np.zeros((256, 256), dtype=np.uint8)
    )                              # Estimated spatial illumination field (uint8 0..255)
    shadow_fraction: float = 0.0   # Fraction of leaf pixels under detected shadow [0..1]


def apply_synthetic_shadow(
    image_rgb: np.ndarray,
    mode: str = "directional",
    shadow_strength: float = 0.55,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Synthesize realistic farm lighting perturbations (cast shadows and uneven
    illumination) on an RGB leaf image for shadow-robustness evaluation.

    Args:
        image_rgb: Input RGB uint8 image (H, W, 3).
        mode: One of 'directional' (diagonal cast shadow), 'canopy' (dappled
              overhanging leaf shadow polygons), or 'uneven' (strong off-center
              illumination gradient).
        shadow_strength: Darkness factor in [0.2, 0.8]; higher means darker shadow.
        seed: Random seed for reproducibility.

    Returns:
        shadowed_rgb: RGB uint8 image with synthetic shadow applied.
        gt_shadow_mask: Binary uint8 mask (1 = shadowed region, 0 = well-lit).
    """
    rng = np.random.default_rng(seed)
    h, w = image_rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if mode == "directional":
        # Diagonal cast shadow across ~45% of the leaf with penumbra transition
        angle = float(rng.uniform(0.45, 0.95))
        proj = (xx * np.cos(angle) + yy * np.sin(angle)) / float(max(h, w))
        thresh = float(rng.uniform(0.42, 0.58))
        raw_shadow = 1.0 / (1.0 + np.exp(-22.0 * (proj - thresh)))
    elif mode == "canopy":
        # Multi-lobe dappled canopy shadow cast by neighboring leaves
        mask_f = np.zeros((h, w), dtype=np.float32)
        for _ in range(3):
            cx = int(rng.integers(int(w * 0.25), int(w * 0.78)))
            cy = int(rng.integers(int(h * 0.22), int(h * 0.78)))
            ax1 = int(rng.integers(int(w * 0.16), int(w * 0.32)))
            ax2 = int(rng.integers(int(h * 0.12), int(h * 0.26)))
            rot = float(rng.uniform(0, 180))
            cv2.ellipse(mask_f, (cx, cy), (ax1, ax2), rot, 0, 360, 1.0, -1)
        raw_shadow = cv2.GaussianBlur(mask_f, (31, 31), 9.0)
    else:
        # Uneven radial illumination gradient (bright corner -> dark opposite side)
        cx, cy = float(w * 0.15), float(h * 0.15)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / np.sqrt(w**2 + h**2)
        raw_shadow = np.clip((dist - 0.25) / 0.65, 0.0, 1.0)

    raw_shadow = np.clip(raw_shadow, 0.0, 1.0)
    gt_shadow_mask = (raw_shadow > 0.45).astype(np.uint8)

    # Apply realistic shadow attenuation in CIE LAB space (attenuates L and slightly
    # cools b* as outdoor skylight shadows shift toward blue-grey)
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    attenuation = 1.0 - shadow_strength * raw_shadow
    lab[:, :, 0] = np.clip(lab[:, :, 0] * attenuation, 0, 255)
    lab[:, :, 2] = np.clip(lab[:, :, 2] - 6.0 * raw_shadow, 0, 255)
    shadowed_rgb = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return shadowed_rgb, gt_shadow_mask


def build_deeplabv3_leaf_segmenter(
    num_classes: int = 2, pretrained_backbone: bool = False
) -> nn.Module:
    """
    Construct torchvision DeepLabV3 with a ResNet-50 backbone for leaf/background
    segmentation.
    """
    model = deeplabv3_resnet50(
        weights="DEFAULT" if pretrained_backbone else None,
        weights_backbone="DEFAULT" if pretrained_backbone else None,
        num_classes=21 if pretrained_backbone else num_classes,
    )
    if pretrained_backbone and num_classes != 21:
        in_channels = model.classifier[4].in_channels
        model.classifier[4] = nn.Conv2d(in_channels, num_classes, kernel_size=1)
    return model


class Stage2Preprocessor:
    """
    Implements Stage 2:
    1. Estimate leaf foreground with OpenCV and optional DeepLabV3 predictions.
    2. Detect cast shadows and uneven illumination on the leaf surface without
       misclassifying dark disease lesions as shadows.
    3. Apply localized (selective) enhancement only to shadowed/low-light leaf
       regions rather than altering the entire image globally.
    """

    def __init__(
        self,
        cnn_size: Tuple[int, int] = (256, 256),
        unet_size: Tuple[int, int] = (96, 96),
        deeplab_weights: Optional[Union[str, Path]] = None,
        use_pretrained_deeplab: bool = False,
        selective_enhancement: bool = True,
        device: str = "cpu",
    ) -> None:
        self.cnn_size = cnn_size
        self.unet_size = unet_size
        self.selective_enhancement = selective_enhancement
        self.device = torch.device(device)
        self.deeplab_model: Optional[nn.Module] = None

        if deeplab_weights is not None and Path(deeplab_weights).exists():
            self.deeplab_model = build_deeplabv3_leaf_segmenter(
                num_classes=2, pretrained_backbone=False
            )
            state = torch.load(deeplab_weights, map_location=self.device)
            self.deeplab_model.load_state_dict(state)
            self.deeplab_model.to(self.device).eval()
        elif use_pretrained_deeplab:
            try:
                self.deeplab_model = build_deeplabv3_leaf_segmenter(
                    num_classes=21, pretrained_backbone=True
                ).to(self.device).eval()
            except Exception:
                self.deeplab_model = None

    @staticmethod
    def remove_noise(image_rgb: np.ndarray) -> np.ndarray:
        """
        Edge-preserving bilateral noise cancellation to remove sensor noise
        while preserving fine leaf lesion boundaries.
        """
        return cv2.bilateralFilter(image_rgb, d=5, sigmaColor=35, sigmaSpace=35)

    @staticmethod
    def enhance_contrast_global(image_rgb: np.ndarray) -> np.ndarray:
        """
        Global CLAHE on the L channel in CIE LAB color space (baseline global method).
        """
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_chan)
        merged = cv2.merge((l_enhanced, a_chan, b_chan))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    @staticmethod
    def detect_shadows_and_illumination(
        image_rgb: np.ndarray, leaf_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Detect cast shadows and uneven illumination strictly inside the segmented
        leaf (`leaf_mask == 1`), distinguishing shadows from dark necrotic lesions:
        - Cast shadows exhibit low low-frequency luminance `L` relative to the leaf's
          bright upper quartile while maintaining green-dominant chromaticity
          (`a*` not strongly shifted toward red/brown lesion tissue).
        - Returns:
            shadow_mask: Binary uint8 mask (1 = shadowed leaf pixel, 0 = well-lit/bg)
            illum_map_uint8: Smooth spatial illumination estimate (0..255 uint8)
            alpha_weight: Soft feather weight in [0.0, 1.0] for localized enhancement
        """
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_chan = lab[:, :, 0]
        a_chan = lab[:, :, 1]  # Lower a* (<128) = greener; higher a* (>132) = brown/necrotic lesion

        leaf_bool = leaf_mask > 0
        if not np.any(leaf_bool):
            zeros_u8 = np.zeros_like(leaf_mask, dtype=np.uint8)
            return zeros_u8, zeros_u8, np.zeros_like(l_chan, dtype=np.float32)

        # Estimate low-frequency spatial illumination field via large-kernel smoothing
        # normalized by smoothed leaf support to avoid black-border bleeding
        leaf_f = leaf_bool.astype(np.float32)
        l_masked = l_chan * leaf_f
        ksize = 31
        num = cv2.GaussianBlur(l_masked, (ksize, ksize), 11.0)
        den = cv2.GaussianBlur(leaf_f, (ksize, ksize), 11.0) + 1e-5
        illum_field = (num / den) * leaf_f

        leaf_illum_vals = illum_field[leaf_bool]
        ref_illum = float(np.percentile(leaf_illum_vals, 82)) + 1e-5
        rel_deficit = np.clip((ref_illum - illum_field) / ref_illum, 0.0, 1.0) * leaf_f

        # Exclude focal high-a* necrotic/rust lesions from strong shadow recovery so true
        # disease spots are never washed out as if they were shadows
        leaf_a_median = float(np.median(a_chan[leaf_bool]))
        lesion_likelihood = np.clip((a_chan - (leaf_a_median + 8.0)) / 18.0, 0.0, 1.0)
        shadow_score = rel_deficit * (1.0 - 0.65 * lesion_likelihood) * leaf_f

        shadow_mask = ((shadow_score > 0.16) & leaf_bool).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_OPEN, kernel)
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, kernel)

        # Smooth feather blending map alpha in [0, 1] confined to leaf pixels
        alpha_weight = cv2.GaussianBlur(
            np.clip(shadow_score * 2.2, 0.0, 1.0), (15, 15), 4.0
        ) * leaf_f
        illum_map_uint8 = np.clip(illum_field, 0, 255).astype(np.uint8)
        return shadow_mask, illum_map_uint8, alpha_weight

    @classmethod
    def enhance_contrast_selective(
        cls, image_rgb: np.ndarray, leaf_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply localized (selective) illumination & contrast enhancement strictly to
        shadowed/unevenly illuminated regions of the segmented leaf, leaving well-lit
        healthy tissue and lesion chromaticity unaltered.
        """
        shadow_mask, illum_map, alpha = cls.detect_shadows_and_illumination(
            image_rgb, leaf_mask
        )
        leaf_bool = leaf_mask > 0
        if not np.any(leaf_bool):
            return image_rgb.copy(), shadow_mask, illum_map

        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_orig = lab[:, :, 0]
        a_orig = lab[:, :, 1]
        b_orig = lab[:, :, 2]

        # Target reference illumination from well-lit leaf region (80th percentile)
        ref_l = float(np.percentile(l_orig[leaf_bool], 80))
        safe_illum = np.maximum(illum_map.astype(np.float32), 25.0)
        gain = np.clip(ref_l / safe_illum, 1.0, 2.35)

        # Local CLAHE on L channel for fine texture recovery inside shadowed zones
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l_orig.astype(np.uint8)).astype(np.float32)
        l_recovered = np.clip(0.65 * (l_orig * gain) + 0.35 * l_clahe, 0.0, 255.0)

        # Selective feather blend: only shadowed regions (alpha > 0) are modified;
        # well-lit regions (alpha == 0) remain identical to l_orig
        l_selective = (1.0 - alpha) * l_orig + alpha * l_recovered

        # Restore subtle warm b* attenuation caused by cool skylight shadows
        b_selective = np.clip(b_orig + 4.0 * alpha, 0.0, 255.0)

        merged_lab = np.stack([l_selective, a_orig, b_selective], axis=-1).astype(
            np.uint8
        )
        selectively_enhanced_rgb = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)
        return selectively_enhanced_rgb, shadow_mask, illum_map

    @staticmethod
    def enhance_contrast(image_rgb: np.ndarray) -> np.ndarray:
        """
        Contrast Limited Adaptive Histogram Equalization (CLAHE) on the L
        channel in CIE LAB color space.
        """
        return Stage2Preprocessor.enhance_contrast_global(image_rgb)

    def segment_leaf_foreground(self, image_rgb: np.ndarray) -> np.ndarray:
        """
        Compute binary leaf mask (1 = leaf foreground, 0 = background).
        """
        h, w = image_rgb.shape[:2]

        deeplab_prob: Optional[np.ndarray] = None
        if self.deeplab_model is not None:
            with torch.no_grad():
                tensor = (
                    torch.from_numpy(image_rgb)
                    .permute(2, 0, 1)
                    .float()
                    .div(255.0)
                    .unsqueeze(0)
                    .to(self.device)
                )
                out = self.deeplab_model(tensor)["out"]
                probs = torch.softmax(out, dim=1)[0]
                if probs.shape[0] == 2:
                    deeplab_prob = probs[1].cpu().numpy()
                else:
                    deeplab_prob = (1.0 - probs[0]).cpu().numpy()

        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

        bw = max(2, int(min(h, w) * 0.04))
        border_lab = np.concatenate(
            [
                lab[:bw, :, :].reshape(-1, 3),
                lab[-bw:, :, :].reshape(-1, 3),
                lab[:, :bw, :].reshape(-1, 3),
                lab[:, -bw:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_median = np.median(border_lab, axis=0)
        bg_std = np.std(border_lab, axis=0) + 5.0

        ab_dist = np.sqrt(
            ((lab[:, :, 1] - bg_median[1]) / bg_std[1]) ** 2
            + ((lab[:, :, 2] - bg_median[2]) / bg_std[2]) ** 2
            + 0.35 * ((lab[:, :, 0] - bg_median[0]) / bg_std[0]) ** 2
        )
        ab_norm = np.clip(
            (ab_dist / (np.percentile(ab_dist, 98) + 1e-6)) * 255, 0, 255
        ).astype(np.uint8)
        _, mask_border = cv2.threshold(
            ab_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        sat_mask = (hsv[:, :, 1] > 32).astype(np.uint8) * 255
        r = image_rgb[:, :, 0].astype(np.float32)
        g = image_rgb[:, :, 1].astype(np.float32)
        b = image_rgb[:, :, 2].astype(np.float32)
        plant_ness = np.maximum(2.0 * g - r - b, r - b)
        plant_norm = np.clip(
            ((plant_ness - plant_ness.min()) / (plant_ness.max() - plant_ness.min() + 1e-6))
            * 255,
            0,
            255,
        ).astype(np.uint8)
        _, mask_plant = cv2.threshold(
            plant_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        combined = cv2.bitwise_or(mask_border, cv2.bitwise_and(sat_mask, mask_plant))
        if deeplab_prob is not None:
            dl_mask = (deeplab_prob > 0.5).astype(np.uint8) * 255
            combined = cv2.bitwise_or(combined, dl_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(
            combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        leaf_mask = np.zeros((h, w), dtype=np.uint8)
        if contours:
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            max_area = cv2.contourArea(contours[0])
            for c in contours:
                if cv2.contourArea(c) >= max(0.15 * max_area, 0.02 * h * w):
                    cv2.drawContours(leaf_mask, [c], -1, 1, thickness=cv2.FILLED)

        if leaf_mask.sum() < 0.05 * (h * w):
            leaf_mask.fill(1)

        return leaf_mask

    def process(self, image_rgb: np.ndarray) -> PreprocessedROI:
        """
        Execute the Stage 2 shadow-robust preprocessing, selective enhancement,
        and background removal pipeline.
        """
        resized_256 = cv2.resize(
            image_rgb, self.cnn_size, interpolation=cv2.INTER_AREA
        )
        denoised_256 = self.remove_noise(resized_256)

        # 1. Separate leaf from background using segmentation
        leaf_mask_256 = self.segment_leaf_foreground(
            self.enhance_contrast_global(denoised_256)
        )

        # 2. Detect shadows/uneven illumination & apply localized enhancement
        if self.selective_enhancement:
            enhanced_256, shadow_mask_256, illum_map_256 = (
                self.enhance_contrast_selective(denoised_256, leaf_mask_256)
            )
        else:
            enhanced_256 = self.enhance_contrast_global(denoised_256)
            shadow_mask_256, illum_map_256, _ = self.detect_shadows_and_illumination(
                denoised_256, leaf_mask_256
            )

        leaf_px = max(1, int(leaf_mask_256.sum()))
        shadow_fraction = round(float(shadow_mask_256.sum()) / float(leaf_px), 4)

        roi_rgb_256 = enhanced_256 * leaf_mask_256[:, :, np.newaxis]

        roi_rgb_96 = cv2.resize(
            roi_rgb_256, self.unet_size, interpolation=cv2.INTER_AREA
        )
        leaf_mask_96 = cv2.resize(
            leaf_mask_256, self.unet_size, interpolation=cv2.INTER_NEAREST
        )

        return PreprocessedROI(
            resized_rgb=resized_256,
            denoised_rgb=denoised_256,
            enhanced_rgb=enhanced_256,
            roi_rgb_256=roi_rgb_256,
            roi_rgb_96=roi_rgb_96,
            leaf_mask_256=leaf_mask_256,
            leaf_mask_96=leaf_mask_96,
            shadow_mask_256=shadow_mask_256,
            illumination_map_256=illum_map_256,
            shadow_fraction=shadow_fraction,
        )
