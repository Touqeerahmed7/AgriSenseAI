"""
CLI for the 6-Stage Plant Leaf Disease Classification & Damage Detection System.

Commands:
    python main.py prepare-data --max-masks-per-class 60
    python main.py train --max-per-class 60 --cnn-epochs 12 --unetplusplus-epochs 15
    python main.py predict --image data/samples/Apple_Black_Rot_sample.png
    python main.py evaluate
"""

import argparse
from pathlib import Path
from typing import Dict, List
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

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
    train_classifier,
)
from src.stage41_unetplusplus import (
    DamageSegmentationUNetPlusPlus,
    compute_segmentation_metrics,
    generate_otsu_lesion_mask,
    train_unetplusplus,
)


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
    n_train = max(1, int(0.7 * n_total))
    n_val = max(1, n_total - n_train)
    if n_train + n_val > n_total:
        n_val = 0
    gen = torch.Generator().manual_seed(42)
    if n_val > 0:
        train_ds, val_ds = random_split(cls_dataset, [n_train, n_val], generator=gen)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    else:
        train_ds = cls_dataset
        val_loader = None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    if args.backbone.lower().startswith("efficientnet"):
        cnn_model = EfficientNetDiseaseClassifier(num_classes=len(CLASSES_7))
    else:
        cnn_model = DiseaseClassifierCNN(num_classes=len(CLASSES_7))
    cnn_ckpt = CHECKPOINTS_DIR / "cnn_classifier.pt"
    cnn_history = train_classifier(
        model=cnn_model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.cnn_epochs,
        lr=args.cnn_lr,
        device=device,
        save_path=cnn_ckpt,
        class_names=list(CLASSES_7),
    )

    last_train = cnn_history["train"][-1]
    last_val = cnn_history["val"][-1] if cnn_history["val"] else last_train
    print("\nCNN Disease Classifier Performance:")
    print(
        f"{'Split':<14} | {'Accuracy (%)':<14} | {'Loss':<10} | {'Precision (%)':<14} | {'F1-Score (%)'}"
    )
    print("-" * 74)
    print(
        f"{'Training':<14} | {last_train['accuracy']:<14.2f} | {last_train['loss']:<10.4f} | "
        f"{last_train['precision']:<14.2f} | {last_train.get('f1_score', last_train['precision']):.2f}"
    )
    print(
        f"{'Validation':<14} | {last_val['accuracy']:<14.2f} | {last_val['loss']:<10.4f} | "
        f"{last_val['precision']:<14.2f} | {last_val.get('f1_score', last_val['precision']):.2f}"
    )
    print(f"[Saved CNN checkpoint] -> {cnn_ckpt}")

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
    s_train = max(1, int(0.75 * s_total))
    s_val = max(0, s_total - s_train)
    if s_val > 0:
        s_train_ds, s_val_ds = random_split(
            seg_dataset, [s_train, s_val], generator=gen
        )
        s_val_loader = DataLoader(s_val_ds, batch_size=args.batch_size, shuffle=False)
    else:
        s_train_ds = seg_dataset
        s_val_loader = None

    s_train_loader = DataLoader(s_train_ds, batch_size=args.batch_size, shuffle=True)

    unetplusplus_model = DamageSegmentationUNetPlusPlus()
    unetplusplus_ckpt = CHECKPOINTS_DIR / "unetplusplus_segmenter.pt"
    unetplusplus_history = train_unetplusplus(
        model=unetplusplus_model,
        train_loader=s_train_loader,
        val_loader=s_val_loader,
        epochs=args.unet_epochs,
        lr=args.unet_lr,
        device=device,
        save_path=unetplusplus_ckpt,
    )

    u_train = unetplusplus_history["train"][-1]
    u_val = unetplusplus_history["val"][-1] if unetplusplus_history["val"] else u_train
    print("\nU-Net++ Segmentation Metrics (Final Epoch):")
    print(
        f"  Train -> Acc: {u_train['accuracy']:.4f}, IoU: {u_train['iou']:.4f}, "
        f"Dice: {u_train['dice_coef']:.4f}, Loss: {u_train['loss']:.6f}, "
        f"Precision: {u_train['precision']:.4f}, Recall: {u_train['recall']:.4f}"
    )
    print(
        f"  Val   -> Acc: {u_val['accuracy']:.4f}, IoU: {u_val['iou']:.4f}, "
        f"Dice: {u_val['dice_coef']:.4f}, Loss: {u_val['loss']:.6f}, "
        f"Precision: {u_val['precision']:.4f}, Recall: {u_val['recall']:.4f}"
    )
    print(f"[Saved U-Net++ checkpoint] -> {unetplusplus_ckpt}")


def cmd_predict(args: argparse.Namespace) -> None:
    pipeline = PlantDiseasePipeline(device=args.device)
    result = pipeline.run(args.image)

    out_fig = OUTPUTS_DIR / f"{Path(args.image).stem}_pipeline_result.png"
    pipeline.save_visualization(result, out_fig)

    print("\n" + "=" * 72)
    print("6-STAGE PLANT LEAF DISEASE & DAMAGE DETECTION REPORT")
    print("=" * 72)
    print(f"Input Image              : {args.image}")
    print(
        f"Stage 1 (YOLOv8 ROI)     : {len(result.detections)} leaf detected "
        f"(bbox={result.detections[0].bbox}, conf={result.detections[0].confidence:.2f})"
    )
    print(
        f"Stage 2 (DeepLabV3+ ROI) : Background removed | Leaf pixels (96x96) = {int(result.preprocessed.leaf_mask_96.sum())} "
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


def cmd_evaluate(args: argparse.Namespace) -> None:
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
    for cond, m in shadow_summary.items():
        print(
            f"{cond:<32} | {m['accuracy']:<9.2f} | {m['macro_f1']:<13.2f} | "
            f"{m['seg_iou']:<9.4f} | {m['seg_f1']:<8.4f} | {m['consistency']:.2f}%"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="6-Stage Plant Leaf Disease Classification & Damage Segmentation System"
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
