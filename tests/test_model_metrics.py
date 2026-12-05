import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from main import _save_metrics_report, _split_sizes
from src.stage3_classifier import evaluate_classifier
from src.stage41_unetplusplus import (
    DamageSegmentationUNetPlusPlus,
    Stage41DamageSegmenter,
    compute_segmentation_metrics,
    select_segmentation_threshold,
)


class FixedClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("logits", torch.tensor([[2.0, 0.0]]))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.logits.expand(inputs.shape[0], -1)


class ModelMetricsTests(unittest.TestCase):
    def test_classifier_reports_macro_metrics_for_all_output_classes(self) -> None:
        loader = DataLoader(
            TensorDataset(torch.zeros((2, 1)), torch.tensor([0, 1])),
            batch_size=2,
        )

        metrics = evaluate_classifier(FixedClassifier(), loader, torch.device("cpu"))

        self.assertEqual(metrics["accuracy"], 50.0)
        self.assertEqual(metrics["precision"], 25.0)
        self.assertEqual(metrics["f1_score"], 33.33)
        self.assertEqual(metrics["macro_precision"], 25.0)
        self.assertEqual(metrics["macro_f1"], 33.33)

    def test_segmentation_reports_binary_macro_metrics(self) -> None:
        metrics = compute_segmentation_metrics(
            np.array([1.0, 1.0], dtype=np.float32),
            np.array([1.0, 0.0], dtype=np.float32),
        )

        self.assertEqual(metrics["iou"], 0.5)
        self.assertEqual(metrics["dice_coef"], 0.6667)
        self.assertEqual(metrics["segmentation_iou"], 0.5)
        self.assertEqual(metrics["dice"], 0.6667)
        self.assertEqual(metrics["macro_precision"], 0.25)
        self.assertEqual(metrics["macro_f1"], 0.3333)

    def test_empty_lesion_mask_perfect_prediction_has_perfect_scores(self) -> None:
        metrics = compute_segmentation_metrics(
            np.zeros((2, 2), dtype=np.float32),
            np.zeros((2, 2), dtype=np.float32),
        )

        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["iou"], 1.0)
        self.assertEqual(metrics["dice_coef"], 1.0)
        self.assertEqual(metrics["macro_precision"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)

    def test_threshold_calibration_improves_dice_without_lowering_accuracy(self) -> None:
        probabilities = np.array([0.60, 0.58, 0.55, 0.10], dtype=np.float32)
        targets = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
        baseline = compute_segmentation_metrics(probabilities, targets, 0.5)

        threshold, calibrated = select_segmentation_threshold(probabilities, targets)

        self.assertNotEqual(threshold, 0.5)
        self.assertGreater(calibrated["dice_coef"], baseline["dice_coef"])
        self.assertGreaterEqual(calibrated["accuracy"], baseline["accuracy"])

    def test_inference_uses_checkpoint_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "segmenter.pt"
            torch.save(
                {
                    "model_state_dict": DamageSegmentationUNetPlusPlus().state_dict(),
                    "threshold": 0.58,
                },
                checkpoint_path,
            )

            segmenter = Stage41DamageSegmenter(weights_path=checkpoint_path)

        self.assertEqual(segmenter.threshold, 0.58)

    def test_split_sizes_always_include_a_held_out_test_set(self) -> None:
        for sample_count in (3, 4, 20):
            sizes = _split_sizes(sample_count)
            self.assertEqual(sum(sizes), sample_count)
            self.assertTrue(all(size > 0 for size in sizes))

    def test_metrics_report_is_written_as_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics_report.json"
            with patch("main.METRICS_REPORT_PATH", path):
                result = _save_metrics_report({"models": {"cnn": {"status": "evaluated"}}})

            self.assertEqual(result, path)
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {"models": {"cnn": {"status": "evaluated"}}},
            )


if __name__ == "__main__":
    unittest.main()
