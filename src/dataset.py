"""
PyTorch Dataset classes for PlantVillage leaf classification (7 classes)
and Otsu lesion segmentation (4 diseased classes).
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.config import (
    CLASSES_7,
    CNN_INPUT_SIZE,
    DISEASED_CLASSES_4,
    MASKS_DATA_DIR,
    PLANTVILLAGE_FOLDER_MAP,
    RAW_DATA_DIR,
    UNET_INPUT_SIZE,
)
from src.stage2_preprocessing import Stage2Preprocessor
from src.stage41_unetplusplus import generate_otsu_lesion_mask


class PlantVillageClassificationDataset(Dataset):
    """
    PyTorch Dataset for Stage 3 DiseaseClassifierCNN (256x256 RGB leaf images).
    Reads directly from the cloned PlantVillage repository
    (`data/PlantVillage-Dataset/raw/color`).
    """

    def __init__(
        self,
        images_root: Union[str, Path] = RAW_DATA_DIR,
        class_names: Optional[List[str]] = None,
        apply_background_removal: bool = True,
        max_samples_per_class: Optional[int] = None,
    ) -> None:
        self.images_root = Path(images_root)
        self.class_names = class_names or list(CLASSES_7)
        self.apply_background_removal = apply_background_removal
        self.preprocessor = Stage2Preprocessor()
        self.samples: List[Tuple[Path, int]] = []

        for idx, cls_name in enumerate(self.class_names):
            candidates = PLANTVILLAGE_FOLDER_MAP.get(cls_name, []) + [
                cls_name,
                cls_name.replace(" ", "_"),
            ]
            for cand in candidates:
                folder = self.images_root / cand
                if folder.exists() and folder.is_dir():
                    files = sorted(
                        [
                            p
                            for p in folder.iterdir()
                            if p.is_file()
                            and p.suffix.lower() in (".png", ".jpg", ".jpeg")
                        ]
                    )
                    if max_samples_per_class is not None and max_samples_per_class > 0:
                        files = files[:max_samples_per_class]
                    for p in files:
                        self.samples.append((p, idx))
                    break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if self.apply_background_removal:
            prep = self.preprocessor.process(rgb)
            roi = prep.roi_rgb_256
        else:
            roi = cv2.resize(rgb, CNN_INPUT_SIZE, interpolation=cv2.INTER_AREA)

        tensor = torch.from_numpy(roi).permute(2, 0, 1).float().div(255.0)
        return tensor, label


class PlantVillageSegmentationDataset(Dataset):
    """
    PyTorch Dataset for Stage 4 DamageSegmentationUNet (96x96 RGB + 96x96 Otsu binary mask).
    Reads directly from the cloned PlantVillage repository
    (`data/PlantVillage-Dataset/raw/color`) and `data/masks`.
    """

    def __init__(
        self,
        images_root: Union[str, Path] = RAW_DATA_DIR,
        masks_root: Optional[Union[str, Path]] = MASKS_DATA_DIR,
        crop_filter: Optional[str] = None,
        max_samples_per_class: Optional[int] = None,
    ) -> None:
        self.images_root = Path(images_root)
        self.masks_root = Path(masks_root) if masks_root else None
        self.preprocessor = Stage2Preprocessor()
        self.items: List[Tuple[Path, Optional[Path], str]] = []

        target_classes = (
            [crop_filter] if crop_filter in DISEASED_CLASSES_4 else list(DISEASED_CLASSES_4)
        )

        for cls_name in target_classes:
            candidates = PLANTVILLAGE_FOLDER_MAP.get(cls_name, []) + [
                cls_name,
                cls_name.replace(" ", "_"),
            ]
            for cand in candidates:
                folder = self.images_root / cand
                if folder.exists() and folder.is_dir():
                    files = sorted(
                        [
                            p
                            for p in folder.iterdir()
                            if p.is_file()
                            and p.suffix.lower() in (".png", ".jpg", ".jpeg")
                        ]
                    )
                    if max_samples_per_class is not None and max_samples_per_class > 0:
                        files = files[:max_samples_per_class]
                    for p in files:
                        mask_path: Optional[Path] = None
                        if self.masks_root is not None:
                            mp = self.masks_root / cand / f"{p.stem}_mask.png"
                            if mp.exists():
                                mask_path = mp
                        self.items.append((p, mask_path, cls_name))
                    break

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path, _ = self.items[index]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prep = self.preprocessor.process(rgb)
        roi_96 = prep.roi_rgb_96

        if mask_path is not None and mask_path.exists():
            m_gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if m_gray.shape[:2] != UNET_INPUT_SIZE:
                m_gray = cv2.resize(
                    m_gray, UNET_INPUT_SIZE, interpolation=cv2.INTER_NEAREST
                )
            mask_bin = (m_gray > 127).astype(np.float32)
        else:
            mask_bin = generate_otsu_lesion_mask(
                roi_96, prep.leaf_mask_96
            ).astype(np.float32)

        img_tensor = torch.from_numpy(roi_96).permute(2, 0, 1).float().div(255.0)
        mask_tensor = torch.from_numpy(mask_bin).unsqueeze(0).float()
        return img_tensor, mask_tensor
