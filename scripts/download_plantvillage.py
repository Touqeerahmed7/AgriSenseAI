import argparse
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from src.config import (
    CLASSES_7,
    CLONED_REPO_DIR,
    DISEASED_CLASSES_4,
    MASKS_DATA_DIR,
    PLANTVILLAGE_FOLDER_MAP,
    SAMPLES_DIR,
)
from src.stage2_preprocessing import Stage2Preprocessor
from src.stage41_unetplusplus import generate_otsu_lesion_mask


REPO_URL = "https://github.com/spMohanty/PlantVillage-Dataset.git"
SPARSE_FOLDERS = [
    "raw/color/Tomato___healthy",
    "raw/color/Tomato___Bacterial_spot",
    "raw/color/Corn_(maize)___healthy",
    "raw/color/Corn_(maize)___Common_rust_",
    "raw/color/Apple___healthy",
    "raw/color/Apple___Black_rot",
    "raw/color/Apple___Cedar_apple_rust",
]


def clone_plantvillage_repo(
    repo_dir: Path = CLONED_REPO_DIR,
    masks_dir: Path = MASKS_DATA_DIR,
    samples_dir: Path = SAMPLES_DIR,
    max_masks_per_class: int = 200,
) -> Path:
    """
    Clone `spMohanty/PlantVillage-Dataset` via git sparse-checkout for the 7 target
    classes (8,613 images), copy real sample images for each class into `data/samples/`,
    and generate Otsu ground-truth masks in `data/masks/`.
    """
    raw_color_dir = repo_dir / "raw" / "color"
    if not raw_color_dir.exists() or not any(raw_color_dir.iterdir()):
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        print(f"Cloning {REPO_URL} into {repo_dir} ...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                REPO_URL,
                str(repo_dir),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "sparse-checkout", "set", *SPARSE_FOLDERS],
            cwd=str(repo_dir),
            check=True,
        )
    else:
        print(f"Using existing cloned PlantVillage dataset at: {raw_color_dir}")

    masks_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    preprocessor = Stage2Preprocessor()

    total_images = 0
    total_masks = 0

    for cls_name in CLASSES_7:
        pv_folder_name = PLANTVILLAGE_FOLDER_MAP[cls_name][0]
        src_cls_dir = raw_color_dir / pv_folder_name
        if not src_cls_dir.exists():
            continue

        img_files = sorted(
            [
                p
                for p in src_cls_dir.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")
            ]
        )
        count = len(img_files)
        total_images += count
        print(f"  Class '{cls_name}' ({pv_folder_name}): {count} real images found")

        # Copy first real image to data/samples/<Class>_sample.png
        if img_files:
            sample_dest = samples_dir / f"{cls_name.replace(' ', '_')}_sample.png"
            bgr0 = cv2.imread(str(img_files[0]))
            if bgr0 is not None:
                cv2.imwrite(str(sample_dest), bgr0)

        # Generate Otsu masks for the 4 diseased classes
        if cls_name in DISEASED_CLASSES_4:
            cls_mask_dir = masks_dir / pv_folder_name
            cls_mask_dir.mkdir(parents=True, exist_ok=True)
            subset = (
                img_files[:max_masks_per_class]
                if max_masks_per_class > 0
                else img_files
            )
            created = 0
            for img_path in subset:
                mask_dest = cls_mask_dir / f"{img_path.stem}_mask.png"
                if not mask_dest.exists():
                    bgr = cv2.imread(str(img_path))
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    prep = preprocessor.process(rgb)
                    mask = generate_otsu_lesion_mask(
                        prep.roi_rgb_96, prep.leaf_mask_96
                    )
                    cv2.imwrite(str(mask_dest), (mask * 255).astype(np.uint8))
                created += 1
            total_masks += created
            print(f"    -> Prepared {created} Otsu masks in {cls_mask_dir}")

    print(
        f"\n[OK] Cloned dataset ready: {total_images} real PlantVillage images, "
        f"{total_masks} precomputed Otsu masks, and 7 real class samples in {samples_dir}"
    )
    return raw_color_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clone PlantVillage dataset via git and generate Otsu segmentation masks."
    )
    parser.add_argument(
        "--mode",
        choices=["clone", "download"],
        default="clone",
        help="Clone the PlantVillage GitHub repo via git sparse-checkout and build Otsu masks.",
    )
    parser.add_argument(
        "--max-masks-per-class",
        type=int,
        default=200,
        help="Number of Otsu masks to precompute per diseased class (0 = all 4,215 images).",
    )
    args = parser.parse_args()
    clone_plantvillage_repo(max_masks_per_class=args.max_masks_per_class)


if __name__ == "__main__":
    main()
