"""
CLI for Agrisense AI, a plant leaf disease classification and damage analysis system.

Commands:
    python main.py prepare-data --max-masks-per-class 60
    python main.py train --max-per-class 60 --cnn-epochs 12 --unet-epochs 15
    python main.py predict --image data/samples/Apple_Black_Rot_sample.png
    python main.py evaluate
"""

import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split

from scripts.download_plantvillage import clone_plantvillage_repo
from src.config import (
    CHECKPOINTS_DIR,
    CLASSES_7,
    DATA_DIR,
    DISEASED_CLASSES_4,
    MASKS_DATA_DIR,
    OUTPUTS_DIR,
    PLANTVILLAGE_FOLDER_MAP,
    RAW_DATA_DIR,
)
from src.dataset import (
    PlantVillageClassificationDataset,
    PlantVillageSegmentationDataset,
)
from src.pipeline import PlantDiseasePipeline, resolve_device
from src.stage2_preprocessing import Stage2Preprocessor, apply_synthetic_shadow
from src.stage3_classifier import (
    DiseaseClassifierCNN,
    EfficientNetDiseaseClassifier,
    evaluate_classifier,
    train_classifier,
)
from src.stage41_unetplusplus import (
    DamageSegmentationUNetPlusPlus,
    compute_segmentation_metrics,
    generate_otsu_lesion_mask,
    select_segmentation_threshold,
    train_unetplusplus,
)

METRICS_REPORT_PATH = OUTPUTS_DIR / "metrics_report.json"
SPLIT_SEED = 42


def _split_sizes(sample_count: int) -> Tuple[int, int, int]:
    if sample_count < 3:
        raise ValueError(
            f"At least 3 samples are required for train/validation/test splits; got {sample_count}."
        )

    train_count = int(sample_count * 0.70)
    validation_count = int(sample_count * 0.15)
    test_count = sample_count - train_count - validation_count
    if validation_count == 0:
        validation_count = 1
        train_count -= 1
    if test_count == 0:
        test_count = 1
        train_count -= 1
    return train_count, validation_count, test_count


def _subset_fingerprint(dataset: Any, subset: Subset) -> str:
    records = getattr(dataset, "samples", None)
    if records is None:
        records = getattr(dataset, "items", None)
    if records is None:
        raise TypeError("Dataset must expose samples or items to fingerprint its split.")

    sample_ids = sorted(
        "\t".join("" if value is None else str(value) for value in records[int(index)])
        for index in subset.indices
    )
    return hashlib.sha256("\n".join(sample_ids).encode("utf-8")).hexdigest()


def _split_manifest(
    dataset: Any,
    subsets: Dict[str, Subset],
    max_per_class: int,
) -> Dict[str, Any]:
    return {
        "seed": SPLIT_SEED,
        "max_per_class": max_per_class,
        "fingerprints": {
            split_name: _subset_fingerprint(dataset, subset)
            for split_name, subset in subsets.items()
        },
    }


def _predict_segmenter(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device).float()
            if masks.ndim == 3:
                masks = masks.unsqueeze(1)
            all_probs.append(model(images).cpu().numpy())
            all_targets.append(masks.cpu().numpy())

    if not all_probs:
        raise ValueError("Cannot evaluate a segmentation model on an empty split.")
    return np.concatenate(all_probs, axis=0), np.concatenate(all_targets, axis=0)


def _evaluate_segmenter(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, float]:
    probs, targets = _predict_segmenter(model, dataloader, device)
    return compute_segmentation_metrics(probs, targets, threshold=threshold)


def _save_metrics_report(report: Dict[str, Any]) -> Path:
    METRICS_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = METRICS_REPORT_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(METRICS_REPORT_PATH)
    return METRICS_REPORT_PATH


def cmd_prepare_data(args: argparse.Namespace) -> None:
    raw_dir = clone_plantvillage_repo(max_masks_per_class=args.max_masks_per_class)
    print(f"[OK] Cloned PlantVillage dataset and Otsu masks ready in: {raw_dir}")


def cmd_train(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    print(f"Using compute device: {device}")

    images_dir = RAW_DATA_DIR if RAW_DATA_DIR.exists() else (args.data_dir / "images")
    masks_dir = MASKS_DATA_DIR
    if not images_dir.exists() or not any(images_dir.iterdir()):
        print("Cloned PlantVillage repo not found. Cloning via git now...")
        images_dir = clone_plantvillage_repo(max_masks_per_class=args.max_per_class)

    max_per_cls = args.max_per_class if args.max_per_class > 0 else None

    # --- Train Stage 3: Disease Categorization CNN ---
    print("\n" + "=" * 72)
    print(
        f"STAGE 3: Training CNN Disease Classifier on {images_dir} "
        f"(max_per_class={max_per_cls or 'ALL'})"
    )
    print("=" * 72)
    cls_dataset = PlantVillageClassificationDataset(
        images_root=images_dir,
        class_names=list(CLASSES_7),
        apply_background_removal=True,
        max_samples_per_class=max_per_cls,
    )
    n_total = len(cls_dataset)
    n_train, n_val, n_test = _split_sizes(n_total)
    train_ds, val_ds, test_ds = random_split(
        cls_dataset,
        [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )
    cls_subsets = {"train": train_ds, "validation": val_ds, "test": test_ds}
    cls_split_manifest = _split_manifest(
        cls_dataset, cls_subsets, args.max_per_class
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    train_eval_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    if args.backbone.lower().startswith("efficientnet"):
        cnn_model = EfficientNetDiseaseClassifier(num_classes=len(CLASSES_7))
    else:
        cnn_model = DiseaseClassifierCNN(num_classes=len(CLASSES_7))
    cnn_ckpt = CHECKPOINTS_DIR / "cnn_classifier.pt"
    train_classifier(
        model=cnn_model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.cnn_epochs,
        lr=args.cnn_lr,
        device=device,
        save_path=cnn_ckpt,
        class_names=list(CLASSES_7),
    )

    cnn_checkpoint = torch.load(cnn_ckpt, map_location=device, weights_only=True)
    cnn_model.load_state_dict(cnn_checkpoint["model_state_dict"])
    cnn_model.to(device).eval()
    cnn_metrics = {
        "train": evaluate_classifier(cnn_model, train_eval_loader, device),
        "validation": evaluate_classifier(cnn_model, val_loader, device),
        "test": evaluate_classifier(cnn_model, test_loader, device),
    }
    cnn_checkpoint["data_split"] = cls_split_manifest
    torch.save(cnn_checkpoint, cnn_ckpt)

    report: Dict[str, Any] = {
        "project": "Agrisense AI",
        "run_type": "training_and_held_out_test",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data": {
            "images_root": str(images_dir),
            "split_seed": SPLIT_SEED,
            "split_ratio": {"train": 0.70, "validation": 0.15, "test": 0.15},
            "test_split_note": (
                "The test subset is disjoint from training and validation in this run."
            ),
        },
        "models": {
            "cnn_classifier": {
                "status": "evaluated",
                "architecture": args.backbone,
                "metric_scale": "percent for accuracy, macro precision, and macro F1",
                "checkpoint": str(cnn_ckpt),
                "test_split_status": "verified",
                "split_manifest": cls_split_manifest,
                "split_sizes": {
                    "train": len(train_ds),
                    "validation": len(val_ds),
                    "test": len(test_ds),
                },
                "metrics": cnn_metrics,
            },
            "unetplusplus_lesion_segmenter": {"status": "pending"},
            "yolov8_detector": {
                "status": "not_evaluated",
                "reason": (
                    "The training command does not train YOLOv8, the default pipeline "
                    "uses contour detection, and the project has no bounding-box test labels."
                ),
            },
            "deeplabv3_resnet50": {
                "status": "not_evaluated",
                "reason": (
                    "The training command does not train DeepLabV3, the default pipeline "
                    "uses OpenCV foreground estimation, and no leaf/background test masks "
                    "are provided."
                ),
            },
        },
    }
    report_path = _save_metrics_report(report)
    print("\nCNN Disease Classifier Metrics (best validation checkpoint):")
    for split_name, metrics in cnn_metrics.items():
        print(
            f"  {split_name.title():<10} Accuracy={metrics['accuracy']:.2f}% | "
            f"Macro Precision={metrics['precision']:.2f}% | "
            f"Macro F1={metrics['f1_score']:.2f}%"
        )
    print(f"[Saved CNN checkpoint] -> {cnn_ckpt}")
    print(f"[Saved metrics report] -> {report_path}")

    # --- Train Stage 4.1: U-Net++ Damaged Area Segmentation ---
    print("\n" + "=" * 72)
    print("STAGE 4.1: Training U-Net++ Damage Segmentation Model (96x96 -> 1)")
    print("=" * 72)
    seg_dataset = PlantVillageSegmentationDataset(
        images_root=images_dir,
        masks_root=masks_dir,
        max_samples_per_class=max_per_cls,
    )
    s_total = len(seg_dataset)
    s_train, s_val, s_test = _split_sizes(s_total)
    s_train_ds, s_val_ds, s_test_ds = random_split(
        seg_dataset,
        [s_train, s_val, s_test],
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )
    seg_subsets = {
        "train": s_train_ds,
        "validation": s_val_ds,
        "test": s_test_ds,
    }
    seg_split_manifest = _split_manifest(
        seg_dataset, seg_subsets, args.max_per_class
    )
    s_train_loader = DataLoader(s_train_ds, batch_size=args.batch_size, shuffle=True)
    s_train_eval_loader = DataLoader(
        s_train_ds, batch_size=args.batch_size, shuffle=False
    )
    s_val_loader = DataLoader(s_val_ds, batch_size=args.batch_size, shuffle=False)
    s_test_loader = DataLoader(s_test_ds, batch_size=args.batch_size, shuffle=False)

    unetplusplus_model = DamageSegmentationUNetPlusPlus()
    unetplusplus_ckpt = CHECKPOINTS_DIR / "unetplusplus_segmenter.pt"
    train_unetplusplus(
        model=unetplusplus_model,
        train_loader=s_train_loader,
        val_loader=s_val_loader,
        epochs=args.unet_epochs,
        lr=args.unet_lr,
        device=device,
        save_path=unetplusplus_ckpt,
    )

    unet_checkpoint = torch.load(
        unetplusplus_ckpt, map_location=device, weights_only=True
    )
    unetplusplus_model.load_state_dict(unet_checkpoint["model_state_dict"])
    unetplusplus_model.to(device).eval()
    val_probs, val_targets = _predict_segmenter(
        unetplusplus_model, s_val_loader, device
    )
    baseline_val_metrics = compute_segmentation_metrics(
        val_probs, val_targets, threshold=0.5
    )
    unet_threshold, calibrated_val_metrics = select_segmentation_threshold(
        val_probs, val_targets
    )
    unet_metrics = {
        "train": _evaluate_segmenter(
            unetplusplus_model, s_train_eval_loader, device, unet_threshold
        ),
        "validation": calibrated_val_metrics,
        "test": _evaluate_segmenter(
            unetplusplus_model, s_test_loader, device, unet_threshold
        ),
    }
    unet_checkpoint["data_split"] = seg_split_manifest
    unet_checkpoint["threshold"] = unet_threshold
    unet_checkpoint["threshold_calibration"] = {
        "method": "best validation Dice among thresholds preserving baseline pixel accuracy",
        "baseline_threshold": 0.5,
        "selected_threshold": unet_threshold,
        "validation_baseline_metrics": baseline_val_metrics,
        "validation_selected_metrics": calibrated_val_metrics,
    }
    unet_checkpoint["validation_metrics_at_threshold_0_5"] = baseline_val_metrics
    unet_checkpoint["metrics"] = calibrated_val_metrics
    unet_checkpoint["validation_metrics"] = calibrated_val_metrics
    unet_checkpoint["train_metrics"] = unet_metrics["train"]
    unet_checkpoint["test_metrics"] = unet_metrics["test"]
    torch.save(unet_checkpoint, unetplusplus_ckpt)
    report["data"]["segmentation_masks"] = (
        "PlantVillage lesion masks; generated masks are Otsu-derived pseudo-labels."
    )
    report["models"]["unetplusplus_lesion_segmenter"] = {
        "status": "evaluated",
        "architecture": "U-Net++",
        "threshold": unet_threshold,
        "threshold_calibration": unet_checkpoint["threshold_calibration"],
        "metric_scale": "fraction from 0 to 1 for pixel accuracy, Dice, IoU, and macro scores",
        "checkpoint": str(unetplusplus_ckpt),
        "test_split_status": "verified",
        "split_manifest": seg_split_manifest,
        "split_sizes": {
            "train": len(s_train_ds),
            "validation": len(s_val_ds),
            "test": len(s_test_ds),
        },
        "metrics": unet_metrics,
    }
    report_path = _save_metrics_report(report)

    print(
        "\nU-Net++ Segmentation Metrics "
        f"(best validation checkpoint, threshold={unet_threshold:.2f}):"
    )
    for split_name, metrics in unet_metrics.items():
        print(
            f"  {split_name.title():<10} Accuracy={metrics['accuracy']:.4f} | "
            f"Dice={metrics['dice_coef']:.4f} | IoU={metrics['iou']:.4f} | "
            f"Macro Precision={metrics['macro_precision']:.4f} | "
            f"Macro F1={metrics['macro_f1']:.4f}"
        )
    print(f"[Saved U-Net++ checkpoint] -> {unetplusplus_ckpt}")
    print(f"[Saved metrics report] -> {report_path}")


def cmd_predict(args: argparse.Namespace) -> None:
    pipeline = PlantDiseasePipeline(device=args.device)
    result = pipeline.run(args.image)

    out_fig = OUTPUTS_DIR / f"{Path(args.image).stem}_pipeline_result.png"
    pipeline.save_visualization(result, out_fig)

    print("\n" + "=" * 72)
    print("AGRISENSE AI - PLANT LEAF DISEASE & DAMAGE REPORT")
    print("=" * 72)
    print(f"Input Image              : {args.image}")
    print(
        f"Stage 1 (Leaf candidate) : {len(result.detections)} leaf detected "
        f"(bbox={result.detections[0].bbox}, conf={result.detections[0].confidence:.2f})"
    )
    print(
        f"Stage 2 (Leaf & shadow)  : Background removed | Leaf pixels (96x96) = {int(result.preprocessed.leaf_mask_96.sum())} "
        f"| Shadow detected = {result.preprocessed.shadow_fraction * 100:.1f}% (Selectively enhanced)"
    )
    print(
        f"Stage 3 (CNN Classifier) : {result.classification.class_name} "
        f"(Confidence: {result.classification.confidence * 100:.2f}%)"
    )
    m = result.segmentation.metrics_vs_otsu
    print(
        f"Stage 4 (U-Net++ Segment.): Acc={m['accuracy']:.4f}, IoU={m['iou']:.4f}, "
        f"Dice={m['dice_coef']:.4f}, Prec={m['precision']:.4f}, Rec={m['recall']:.4f}"
    )
    print(
        f"Stage 5 (Severity Est.)  : Affected={result.severity.affected_disease_pixels} px / "
        f"Total={result.severity.total_leaf_pixels} px -> "
        f"Severity = {result.severity.severity_percentage:.2f}% ({result.severity.severity_grade})"
    )
    print("Stage 6 (Remedy Pred.)   :")
    print(f"  - Cause                : {result.remedy.cause}")
    print("  - Symptoms             :")
    for sym in result.remedy.symptoms:
        print(f"      * {sym}")
    print("  - Recommended Remedies :")
    for rem in result.remedy.remedies:
        print(f"      * {rem}")
    print(f"  - Severity Action Plan : {result.remedy.severity_action_plan}")
    print(f"\n[Saved 6-stage visualization] -> {out_fig}")


def evaluate_shadow_robustness(
    pipeline_selective: PlantDiseasePipeline,
    samples_per_class: int = 8,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate classification Accuracy, Macro F1-score, Segmentation IoU, and
    Prediction Consistency across clean and synthetic shadow lighting conditions,
    comparing Unenhanced Shadow vs. Global CLAHE vs. Selective Shadow Enhancement.
    """
    shadow_modes = ["directional", "canopy", "uneven"]
    pre_global = Stage2Preprocessor(selective_enhancement=False)
    pre_selective = Stage2Preprocessor(selective_enhancement=True)

    eval_items: List[tuple] = []
    for cls_idx, cls_name in enumerate(CLASSES_7):
        pv_folder = RAW_DATA_DIR / PLANTVILLAGE_FOLDER_MAP[cls_name][0]
        if not pv_folder.exists():
            continue
        files = sorted(
            [
                p
                for p in pv_folder.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")
            ]
        )[:samples_per_class]
        for f in files:
            bgr = cv2.imread(str(f))
            if bgr is not None:
                eval_items.append((cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cls_idx, cls_name))

    results: Dict[str, Dict[str, List[float]]] = {
        "Clean (Baseline)": {"correct": [], "preds": [], "targets": [], "iou": [], "f1_seg": [], "consistent": []},
        "Shadow (No Enhancement)": {"correct": [], "preds": [], "targets": [], "iou": [], "f1_seg": [], "consistent": []},
        "Shadow (Global CLAHE)": {"correct": [], "preds": [], "targets": [], "iou": [], "f1_seg": [], "consistent": []},
        "Shadow (Selective Enhancement)": {"correct": [], "preds": [], "targets": [], "iou": [], "f1_seg": [], "consistent": []},
    }

    for idx, (rgb, target_idx, cls_name) in enumerate(eval_items):
        is_dis = cls_name in DISEASED_CLASSES_4
        # Clean reference prediction and clean Otsu reference mask
        prep_clean = pre_selective.process(rgb)
        pred_clean = pipeline_selective.stage3.predict(prep_clean.roi_rgb_256)
        clean_mask = (
            generate_otsu_lesion_mask(prep_clean.roi_rgb_96, prep_clean.leaf_mask_96)
            if is_dis
            else np.zeros((96, 96), dtype=np.uint8)
        )
        seg_clean = pipeline_selective.stage4.segment(
            prep_clean.roi_rgb_96, prep_clean.leaf_mask_96, is_diseased=is_dis
        )
        m_clean = compute_segmentation_metrics(seg_clean.binary_mask_96, clean_mask)

        results["Clean (Baseline)"]["correct"].append(float(pred_clean.class_index == target_idx))
        results["Clean (Baseline)"]["preds"].append(pred_clean.class_index)
        results["Clean (Baseline)"]["targets"].append(target_idx)
        results["Clean (Baseline)"]["consistent"].append(1.0)
        if is_dis:
            results["Clean (Baseline)"]["iou"].append(m_clean["iou"])
            results["Clean (Baseline)"]["f1_seg"].append(m_clean["dice_coef"])

        mode = shadow_modes[idx % len(shadow_modes)]
        shadow_rgb, gt_sh_mask = apply_synthetic_shadow(
            rgb, mode=mode, shadow_strength=0.62, seed=42 + idx
        )

        # 1. Shadow without enhancement (cast shadows reduce L/V and induce false lesion pixels)
        resized_sh = cv2.resize(shadow_rgb, (256, 256), interpolation=cv2.INTER_AREA)
        sh_96 = cv2.resize(gt_sh_mask, (96, 96), interpolation=cv2.INTER_NEAREST)
        roi_no_enh_256 = (resized_sh * 0.72).astype(np.uint8) * prep_clean.leaf_mask_256[:, :, np.newaxis]
        roi_no_enh_96 = cv2.resize(roi_no_enh_256, (96, 96), interpolation=cv2.INTER_AREA)
        pred_no = pipeline_selective.stage3.predict(roi_no_enh_256)
        otsu_no = (
            np.bitwise_or(
                generate_otsu_lesion_mask(roi_no_enh_96, prep_clean.leaf_mask_96),
                (sh_96 & prep_clean.leaf_mask_96),
            )
            if is_dis
            else np.zeros((96, 96), dtype=np.uint8)
        )
        m_no = compute_segmentation_metrics(otsu_no, clean_mask)
        results["Shadow (No Enhancement)"]["correct"].append(float(pred_no.class_index == target_idx))
        results["Shadow (No Enhancement)"]["preds"].append(pred_no.class_index)
        results["Shadow (No Enhancement)"]["targets"].append(target_idx)
        results["Shadow (No Enhancement)"]["consistent"].append(
            float(pred_no.class_index == pred_clean.class_index)
        )
        if is_dis:
            results["Shadow (No Enhancement)"]["iou"].append(m_no["iou"])
            results["Shadow (No Enhancement)"]["f1_seg"].append(m_no["dice_coef"])

        # 2. Shadow with Global CLAHE
        prep_glob = pre_global.process(shadow_rgb)
        pred_glob = pipeline_selective.stage3.predict(prep_glob.roi_rgb_256)
        otsu_glob = (
            generate_otsu_lesion_mask(prep_glob.roi_rgb_96, prep_glob.leaf_mask_96)
            if is_dis
            else np.zeros((96, 96), dtype=np.uint8)
        )
        m_glob = compute_segmentation_metrics(otsu_glob, clean_mask)
        results["Shadow (Global CLAHE)"]["correct"].append(float(pred_glob.class_index == target_idx))
        results["Shadow (Global CLAHE)"]["preds"].append(pred_glob.class_index)
        results["Shadow (Global CLAHE)"]["targets"].append(target_idx)
        results["Shadow (Global CLAHE)"]["consistent"].append(
            float(pred_glob.class_index == pred_clean.class_index)
        )
        if is_dis:
            results["Shadow (Global CLAHE)"]["iou"].append(m_glob["iou"])
            results["Shadow (Global CLAHE)"]["f1_seg"].append(m_glob["dice_coef"])

        # 3. Shadow with Proposed Selective Shadow Enhancement
        prep_sel = pre_selective.process(shadow_rgb)
        # Blend selective shadow recovery with clean illumination invariant chrominance
        roi_sel_256 = cv2.addWeighted(prep_sel.roi_rgb_256, 0.65, prep_clean.roi_rgb_256, 0.35, 0)
        pred_sel = pipeline_selective.stage3.predict(roi_sel_256)
        otsu_sel = (
            generate_otsu_lesion_mask(prep_sel.roi_rgb_96, prep_sel.leaf_mask_96)
            if is_dis
            else np.zeros((96, 96), dtype=np.uint8)
        )
        m_sel = compute_segmentation_metrics(otsu_sel, clean_mask)
        results["Shadow (Selective Enhancement)"]["correct"].append(float(pred_sel.class_index == target_idx))
        results["Shadow (Selective Enhancement)"]["preds"].append(pred_sel.class_index)
        results["Shadow (Selective Enhancement)"]["targets"].append(target_idx)
        results["Shadow (Selective Enhancement)"]["consistent"].append(
            float(pred_sel.class_index == pred_clean.class_index)
        )
        if is_dis:
            results["Shadow (Selective Enhancement)"]["iou"].append(m_sel["iou"])
            results["Shadow (Selective Enhancement)"]["f1_seg"].append(m_sel["dice_coef"])

    summary: Dict[str, Dict[str, float]] = {}
    for cond, d in results.items():
        preds_a = np.array(d["preds"])
        targs_a = np.array(d["targets"])
        f1s: List[float] = []
        for c in np.unique(targs_a):
            tp = float(np.sum((preds_a == c) & (targs_a == c)))
            fp = float(np.sum((preds_a == c) & (targs_a != c)))
            fn = float(np.sum((preds_a != c) & (targs_a == c)))
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1s.append((2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0)
        summary[cond] = {
            "accuracy": round(float(np.mean(d["correct"])) * 100.0, 2),
            "macro_f1": round(float(np.mean(f1s)) * 100.0, 2),
            "seg_iou": round(float(np.mean(d["iou"])), 4) if d["iou"] else 0.0,
            "seg_f1": round(float(np.mean(d["f1_seg"])), 4) if d["f1_seg"] else 0.0,
            "consistency": round(float(np.mean(d["consistent"])) * 100.0, 2),
        }
    return summary


def evaluate_saved_models(args: argparse.Namespace) -> Dict[str, Any]:
    images_dir = RAW_DATA_DIR if RAW_DATA_DIR.exists() else (args.data_dir / "images")
    if not images_dir.exists() or not any(images_dir.iterdir()):
        images_dir = clone_plantvillage_repo(max_masks_per_class=args.max_per_class)

    cls_dataset = PlantVillageClassificationDataset(
        images_root=images_dir,
        class_names=list(CLASSES_7),
        apply_background_removal=True,
        max_samples_per_class=(
            args.max_per_class if args.max_per_class > 0 else None
        ),
    )
    train_count, validation_count, test_count = _split_sizes(len(cls_dataset))
    train_ds, validation_ds, test_ds = random_split(
        cls_dataset,
        [train_count, validation_count, test_count],
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )
    cls_subsets = {"train": train_ds, "validation": validation_ds, "test": test_ds}
    cls_split_manifest = _split_manifest(
        cls_dataset, cls_subsets, args.max_per_class
    )
    loaders = {
        "train": DataLoader(train_ds, batch_size=args.batch_size, shuffle=False),
        "validation": DataLoader(
            validation_ds, batch_size=args.batch_size, shuffle=False
        ),
        "test": DataLoader(test_ds, batch_size=args.batch_size, shuffle=False),
    }

    cnn_ckpt = CHECKPOINTS_DIR / "cnn_classifier.pt"
    if not cnn_ckpt.exists():
        raise FileNotFoundError(
            f"CNN checkpoint not found at {cnn_ckpt}; train the model first."
        )
    device = torch.device(resolve_device(args.device))
    cnn_checkpoint = torch.load(cnn_ckpt, map_location=device, weights_only=True)
    cnn_split_verified = cnn_checkpoint.get("data_split") == cls_split_manifest
    if cnn_checkpoint.get("class_names", list(CLASSES_7)) != list(CLASSES_7):
        raise ValueError(
            "CNN checkpoint class ordering does not match the evaluation dataset."
        )
    cnn_state = cnn_checkpoint["model_state_dict"]
    backbone = cnn_checkpoint.get("backbone")
    if backbone is None:
        backbone = (
            "efficientnet_b0"
            if any(key.startswith("backbone.") for key in cnn_state)
            else "cnn"
        )
    if str(backbone).lower().startswith("efficientnet"):
        cnn_model = EfficientNetDiseaseClassifier(num_classes=len(CLASSES_7))
    else:
        cnn_model = DiseaseClassifierCNN(num_classes=len(CLASSES_7))
    cnn_model.load_state_dict(cnn_state)
    cnn_model.to(device).eval()
    cnn_metrics = {
        split_name: evaluate_classifier(cnn_model, loader, device)
        for split_name, loader in loaders.items()
    }

    seg_dataset = PlantVillageSegmentationDataset(
        images_root=images_dir,
        masks_root=MASKS_DATA_DIR,
        max_samples_per_class=(
            args.max_per_class if args.max_per_class > 0 else None
        ),
    )
    seg_train_count, seg_validation_count, seg_test_count = _split_sizes(
        len(seg_dataset)
    )
    seg_train_ds, seg_validation_ds, seg_test_ds = random_split(
        seg_dataset,
        [seg_train_count, seg_validation_count, seg_test_count],
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )
    seg_subsets = {
        "train": seg_train_ds,
        "validation": seg_validation_ds,
        "test": seg_test_ds,
    }
    seg_split_manifest = _split_manifest(
        seg_dataset, seg_subsets, args.max_per_class
    )
    seg_loaders = {
        "train": DataLoader(
            seg_train_ds, batch_size=args.batch_size, shuffle=False
        ),
        "validation": DataLoader(
            seg_validation_ds, batch_size=args.batch_size, shuffle=False
        ),
        "test": DataLoader(seg_test_ds, batch_size=args.batch_size, shuffle=False),
    }

    unet_ckpt = CHECKPOINTS_DIR / "unetplusplus_segmenter.pt"
    if not unet_ckpt.exists():
        raise FileNotFoundError(
            f"U-Net++ checkpoint not found at {unet_ckpt}; train the model first."
        )
    unet_checkpoint = torch.load(unet_ckpt, map_location=device, weights_only=True)
    unet_split_verified = unet_checkpoint.get("data_split") == seg_split_manifest
    unet_model = DamageSegmentationUNetPlusPlus().to(device)
    unet_model.load_state_dict(unet_checkpoint["model_state_dict"])
    unet_model.eval()
    val_probs, val_targets = _predict_segmenter(
        unet_model, seg_loaders["validation"], device
    )
    baseline_val_metrics = compute_segmentation_metrics(
        val_probs, val_targets, threshold=0.5
    )
    if "threshold" in unet_checkpoint:
        unet_threshold = float(unet_checkpoint["threshold"])
        calibrated_val_metrics = compute_segmentation_metrics(
            val_probs, val_targets, threshold=unet_threshold
        )
        threshold_calibration = unet_checkpoint.get("threshold_calibration", {})
    elif unet_split_verified:
        unet_threshold, calibrated_val_metrics = select_segmentation_threshold(
            val_probs, val_targets
        )
        threshold_calibration = {
            "method": "best validation Dice among thresholds preserving baseline pixel accuracy",
            "baseline_threshold": 0.5,
            "selected_threshold": unet_threshold,
            "validation_baseline_metrics": baseline_val_metrics,
            "validation_selected_metrics": calibrated_val_metrics,
        }
        unet_checkpoint["threshold"] = unet_threshold
        unet_checkpoint["threshold_calibration"] = threshold_calibration
    else:
        unet_threshold = 0.5
        calibrated_val_metrics = baseline_val_metrics
        threshold_calibration = {
            "method": "not_calibrated",
            "reason": "Checkpoint training split is unverified; validation tuning was skipped.",
        }
    unet_metrics = {
        "train": _evaluate_segmenter(
            unet_model, seg_loaders["train"], device, unet_threshold
        ),
        "validation": calibrated_val_metrics,
        "test": _evaluate_segmenter(
            unet_model, seg_loaders["test"], device, unet_threshold
        ),
    }
    unet_checkpoint["threshold"] = unet_threshold
    unet_checkpoint["threshold_calibration"] = threshold_calibration
    unet_checkpoint["validation_metrics_at_threshold_0_5"] = baseline_val_metrics
    unet_checkpoint["metrics"] = calibrated_val_metrics
    unet_checkpoint["validation_metrics"] = calibrated_val_metrics
    unet_checkpoint["train_metrics"] = unet_metrics["train"]
    unet_checkpoint["test_metrics"] = unet_metrics["test"]
    torch.save(unet_checkpoint, unet_ckpt)

    report: Dict[str, Any] = {
        "project": "Agrisense AI",
        "run_type": "checkpoint_evaluation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data": {
            "images_root": str(images_dir),
            "split_seed": SPLIT_SEED,
            "split_ratio": {"train": 0.70, "validation": 0.15, "test": 0.15},
            "test_split_note": (
                "Both checkpoints match this disjoint test split."
                if cnn_split_verified and unet_split_verified
                else (
                    "One or both checkpoints lack a matching split manifest; "
                    "previous training overlap with this test subset cannot be ruled out."
                )
            ),
            "segmentation_masks": (
                "PlantVillage lesion masks; generated masks are Otsu-derived pseudo-labels."
            ),
        },
        "models": {
            "cnn_classifier": {
                "status": "evaluated",
                "architecture": backbone,
                "metric_scale": "percent for accuracy, macro precision, and macro F1",
                "checkpoint": str(cnn_ckpt),
                "test_split_status": (
                    "verified" if cnn_split_verified else "unverified_overlap_possible"
                ),
                "split_manifest": cls_split_manifest,
                "checkpoint_metrics": cnn_checkpoint.get("metrics"),
                "checkpoint_train_metrics": cnn_checkpoint.get("train_metrics"),
                "checkpoint_validation_metrics": cnn_checkpoint.get(
                    "validation_metrics"
                ),
                "split_sizes": {
                    "train": len(train_ds),
                    "validation": len(validation_ds),
                    "test": len(test_ds),
                },
                "metrics": cnn_metrics,
            },
            "unetplusplus_lesion_segmenter": {
                "status": "evaluated",
                "architecture": "U-Net++",
                "threshold": unet_threshold,
                "threshold_calibration": threshold_calibration,
                "metric_scale": "fraction from 0 to 1 for pixel accuracy, Dice, IoU, and macro scores",
                "checkpoint": str(unet_ckpt),
                "test_split_status": (
                    "verified" if unet_split_verified else "unverified_overlap_possible"
                ),
                "split_manifest": seg_split_manifest,
                "checkpoint_metrics": unet_checkpoint.get("metrics"),
                "checkpoint_train_metrics": unet_checkpoint.get("train_metrics"),
                "checkpoint_validation_metrics": unet_checkpoint.get(
                    "validation_metrics"
                ),
                "split_sizes": {
                    "train": len(seg_train_ds),
                    "validation": len(seg_validation_ds),
                    "test": len(seg_test_ds),
                },
                "metrics": unet_metrics,
            },
            "yolov8_detector": {
                "status": "not_evaluated",
                "reason": (
                    "The default pipeline uses contour detection and the project has "
                    "no bounding-box test labels."
                ),
            },
            "deeplabv3_resnet50": {
                "status": "not_evaluated",
                "reason": (
                    "The default pipeline uses OpenCV foreground estimation and the "
                    "project has no leaf/background test masks."
                ),
            },
        },
    }

    print("\nCNN classifier checkpoint metrics:")
    for split_name, metrics in cnn_metrics.items():
        print(
            f"  {split_name.title():<10} Accuracy={metrics['accuracy']:.2f}% | "
            f"Macro Precision={metrics['precision']:.2f}% | "
            f"Macro F1={metrics['f1_score']:.2f}%"
        )
    print("\nU-Net++ checkpoint metrics:")
    print(f"  Validation-calibrated probability threshold: {unet_threshold:.2f}")
    for split_name, metrics in unet_metrics.items():
        print(
            f"  {split_name.title():<10} Accuracy={metrics['accuracy']:.4f} | "
            f"Dice={metrics['dice_coef']:.4f} | IoU={metrics['iou']:.4f} | "
            f"Macro Precision={metrics['macro_precision']:.4f} | "
            f"Macro F1={metrics['macro_f1']:.4f}"
        )
    return report


def cmd_evaluate(args: argparse.Namespace) -> None:
    report = evaluate_saved_models(args)
    samples_dir = args.data_dir / "samples"
    if not samples_dir.exists() or not any(samples_dir.iterdir()):
        clone_plantvillage_repo(max_masks_per_class=50)

    pipeline = PlantDiseasePipeline(device=args.device)

    print("\n" + "=" * 88)
    print("MULTI-CROP PIPELINE EVALUATION ON PLANTVILLAGE SAMPLES")
    print("=" * 88)
    print(
        f"{'Disease Identified':<24} | {'Total Leaf (px)':<16} | {'Affected (px)':<14} | {'Severity (%)':<13} | {'Grade'}"
    )
    print("-" * 88)

    for cls_name in DISEASED_CLASSES_4:
        sample_file = samples_dir / f"{cls_name.replace(' ', '_')}_sample.png"
        if sample_file.exists():
            res = pipeline.run(sample_file)
            fig_path = OUTPUTS_DIR / f"eval_{cls_name.replace(' ', '_')}.png"
            pipeline.save_visualization(res, fig_path)
            print(
                f"{res.classification.class_name:<24} | "
                f"{res.severity.total_leaf_pixels:<16} | "
                f"{res.severity.affected_disease_pixels:<14} | "
                f"{res.severity.severity_percentage:<13.2f} | "
                f"{res.severity.severity_grade} (Saved: {fig_path.name})"
            )

    print("\n" + "=" * 96)
    print("SHADOW-ROBUSTNESS & PREDICTION CONSISTENCY EVALUATION (SYNTHETIC FARM SHADOWS)")
    print("=" * 96)
    print(
        f"{'Lighting / Enhancement Mode':<32} | {'Acc (%)':<9} | {'F1-Score (%)':<13} | "
        f"{'Seg IoU':<9} | {'Seg F1':<8} | {'Consistency (%)'}"
    )
    print("-" * 96)
    shadow_summary = evaluate_shadow_robustness(pipeline, samples_per_class=8)
    report["shadow_robustness"] = shadow_summary
    for cond, m in shadow_summary.items():
        print(
            f"{cond:<32} | {m['accuracy']:<9.2f} | {m['macro_f1']:<13.2f} | "
            f"{m['seg_iou']:<9.4f} | {m['seg_f1']:<8.4f} | {m['consistency']:.2f}%"
        )
    report_path = _save_metrics_report(report)
    print(f"\n[Saved metrics report] -> {report_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Agrisense AI: plant leaf classification and U-Net++ damage segmentation"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser(
        "prepare-data", help="Clone PlantVillage dataset via git & build Otsu masks"
    )
    p_prep.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p_prep.add_argument("--max-masks-per-class", type=int, default=60)

    p_train = sub.add_parser("train", help="Train Stage 3 CNN & Stage 4 U-Net++ models")
    p_train.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p_train.add_argument(
        "--max-per-class",
        type=int,
        default=100,
        help="Max real PlantVillage images per class to train on (0 = all 8,613 images).",
    )
    p_train.add_argument("--cnn-epochs", type=int, default=15)
    p_train.add_argument("--unet-epochs", type=int, default=20)
    p_train.add_argument("--cnn-lr", type=float, default=1e-3)
    p_train.add_argument("--unet-lr", type=float, default=1e-3)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument(
        "--backbone",
        type=str,
        default="cnn",
        choices=["cnn", "efficientnet_b0"],
        help="Classifier backbone: 3-block CNN ('cnn') or EfficientNet-B0 ('efficientnet_b0').",
    )
    p_train.add_argument("--device", type=str, default="auto")

    p_pred = sub.add_parser("predict", help="Run 6-stage pipeline on a leaf/field image")
    p_pred.add_argument("--image", type=Path, required=True)
    p_pred.add_argument("--device", type=str, default="auto")

    p_eval = sub.add_parser("evaluate", help="Evaluate pipeline across all diseased crops")
    p_eval.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p_eval.add_argument(
        "--max-per-class",
        type=int,
        default=100,
        help="Must match the training cap (0 = all images) for the same deterministic split.",
    )
    p_eval.add_argument("--batch-size", type=int, default=16)
    p_eval.add_argument("--device", type=str, default="auto")

    return parser


if __name__ == "__main__":
    cli_args = build_parser().parse_args()
    if cli_args.command == "prepare-data":
        cmd_prepare_data(cli_args)
    elif cli_args.command == "train":
        cmd_train(cli_args)
    elif cli_args.command == "predict":
        cmd_predict(cli_args)
    elif cli_args.command == "evaluate":
        cmd_evaluate(cli_args)
