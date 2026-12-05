"""
Stage 3: Plant Leaf Disease Categorization using a 3-Block CNN Architecture.

Layered Architecture:
1. Input Layer:             (B, 3, 256, 256)
2. Convolution Layer 1:     64 filters, 3x3, stride=2, 'same' padding, ReLU -> (B, 64, 128, 128)
3. Max Pooling 1:           2x2 pool, stride=2                              -> (B, 64, 64, 64)
4. Convolution Layer 2:     32 filters, 3x3, stride=2, 'same' padding, ReLU -> (B, 32, 32, 32)
5. Max Pooling 2:           2x2 pool, stride=2                              -> (B, 32, 16, 16)
6. Convolution Layer 3:     32 filters, 3x3, stride=2, 'same' padding, ReLU -> (B, 32, 8, 8)
7. Max Pooling 3:           2x2 pool, stride=2                              -> (B, 32, 4, 4)
8. Flatten / FC Layer:      4 * 4 * 32 = 512 units                          -> (B, 512)
9. Dense Output Layer:      num_classes + Softmax
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0

from src.config import CLASSES_7, CNN_INPUT_SIZE


@dataclass
class ClassificationPrediction:
    """Output of Stage 3 Disease Classifier."""

    class_index: int
    class_name: str
    confidence: float
    probabilities: Dict[str, float]
    is_diseased: bool


class DiseaseClassifierCNN(nn.Module):
    """
    3-Conv-Block Convolutional Neural Network for leaf disease classification.
    """

    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.conv1 = nn.Conv2d(
            in_channels=3, out_channels=64, kernel_size=3, stride=2, padding=1
        )
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(
            in_channels=64, out_channels=32, kernel_size=3, stride=2, padding=1
        )
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, stride=2, padding=1
        )
        self.relu3 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32 * 4 * 4, 512)
        self.relu_fc = nn.ReLU(inplace=True)
        self.dense_out = nn.Linear(512, num_classes)

    def forward_features(self, x: torch.Tensor) -> Dict[str, Tuple[int, ...]]:
        """
        Trace intermediate layer shapes in channels-last format `(B, H, W, C)`.
        """
        shapes: Dict[str, Tuple[int, ...]] = {}
        b, c, h, w = x.shape
        shapes["Input Layer"] = (b, h, w, c)

        x = self.relu1(self.conv1(x))
        shapes["Convolution Layer 1"] = (x.shape[0], x.shape[2], x.shape[3], x.shape[1])
        x = self.pool1(x)
        shapes["Max Pooling 1"] = (x.shape[0], x.shape[2], x.shape[3], x.shape[1])

        x = self.relu2(self.conv2(x))
        shapes["Convolution Layer 2"] = (x.shape[0], x.shape[2], x.shape[3], x.shape[1])
        x = self.pool2(x)
        shapes["Max Pooling 2"] = (x.shape[0], x.shape[2], x.shape[3], x.shape[1])

        x = self.relu3(self.conv3(x))
        shapes["Convolution Layer 3"] = (x.shape[0], x.shape[2], x.shape[3], x.shape[1])
        x = self.pool3(x)
        shapes["Max Pooling 3"] = (x.shape[0], x.shape[2], x.shape[3], x.shape[1])

        x = self.flatten(x)
        x = self.relu_fc(self.fc(x))
        shapes["Fully Connected Layer"] = (x.shape[0], x.shape[1])

        out = self.dense_out(x)
        shapes["Dense Layer"] = (out.shape[0], out.shape[1])
        return shapes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.relu_fc(self.fc(x))
        logits = self.dense_out(x)
        return logits


class EfficientNetDiseaseClassifier(nn.Module):
    """
    EfficientNet-B0 classifier for shadow-robust plant leaf disease detection.
    """

    def __init__(self, num_classes: int = 7, pretrained: bool = False) -> None:
        super().__init__()
        self.num_classes = num_classes
        weights = "DEFAULT" if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class Stage3DiseaseClassifier:
    """
    Wrapper for training, evaluating, and running inference with the Stage 3
    disease classifier (supports 3-Block CNN or EfficientNet-B0).
    """

    def __init__(
        self,
        class_names: Optional[List[str]] = None,
        weights_path: Optional[Union[str, Path]] = None,
        backbone: str = "cnn",
        device: str = "cpu",
    ) -> None:
        self.class_names = class_names or list(CLASSES_7)
        self.backbone_name = backbone
        self.device = torch.device(device)
        self.model = self._build_model(self.backbone_name, len(self.class_names)).to(
            self.device
        )
        self.has_trained_weights = False

        if weights_path is not None and Path(weights_path).exists():
            state = torch.load(weights_path, map_location=self.device)
            if isinstance(state, dict) and "model_state_dict" in state:
                if "class_names" in state:
                    self.class_names = state["class_names"]
                if "backbone" in state:
                    self.backbone_name = state["backbone"]
                self.model = self._build_model(
                    self.backbone_name, len(self.class_names)
                ).to(self.device)
                self.model.load_state_dict(state["model_state_dict"])
            else:
                self.model.load_state_dict(state)
            self.has_trained_weights = True
        self.model.eval()

    @staticmethod
    def _build_model(backbone: str, num_classes: int) -> nn.Module:
        if backbone.lower().startswith("efficientnet"):
            return EfficientNetDiseaseClassifier(num_classes=num_classes)
        return DiseaseClassifierCNN(num_classes=num_classes)

    def predict(self, roi_rgb_256: np.ndarray) -> ClassificationPrediction:
        """
        Classify a 256x256 RGB leaf image into one of the configured classes.
        """
        if roi_rgb_256.shape[:2] != CNN_INPUT_SIZE:
            roi_rgb_256 = cv2.resize(
                roi_rgb_256, CNN_INPUT_SIZE, interpolation=cv2.INTER_AREA
            )

        tensor = (
            torch.from_numpy(roi_rgb_256)
            .permute(2, 0, 1)
            .float()
            .div(255.0)
            .unsqueeze(0)
            .to(self.device)
        )

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        idx = int(np.argmax(probs))
        name = self.class_names[idx]
        conf = float(probs[idx])
        prob_dict = {
            cls_name: round(float(probs[i]), 4)
            for i, cls_name in enumerate(self.class_names)
        }
        is_diseased = "healthy" not in name.lower()

        return ClassificationPrediction(
            class_index=idx,
            class_name=name,
            confidence=round(conf, 4),
            probabilities=prob_dict,
            is_diseased=is_diseased,
        )


def evaluate_classifier(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate CNN classifier on a DataLoader and compute Accuracy (%), Loss,
    and macro Precision (%).
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = images.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    if total_samples == 0:
        return {
            "accuracy": 0.0,
            "loss": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "macro_precision": 0.0,
            "macro_f1": 0.0,
        }

    preds_arr = np.array(all_preds)
    targets_arr = np.array(all_targets)
    accuracy = float((preds_arr == targets_arr).mean()) * 100.0
    avg_loss = total_loss / total_samples

    unique_classes = np.arange(logits.shape[1])
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    for c in unique_classes:
        tp = float(np.sum((preds_arr == c) & (targets_arr == c)))
        fp = float(np.sum((preds_arr == c) & (targets_arr != c)))
        fn = float(np.sum((preds_arr != c) & (targets_arr == c)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    macro_precision = (float(np.mean(precisions)) * 100.0) if precisions else 0.0
    macro_recall = (float(np.mean(recalls)) * 100.0) if recalls else 0.0
    macro_f1 = (float(np.mean(f1s)) * 100.0) if f1s else 0.0

    return {
        "accuracy": round(accuracy, 2),
        "loss": round(avg_loss, 4),
        "precision": round(macro_precision, 2),
        "recall": round(macro_recall, 2),
        "f1_score": round(macro_f1, 2),
        "macro_precision": round(macro_precision, 2),
        "macro_f1": round(macro_f1, 2),
    }


def train_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    epochs: int = 20,
    lr: float = 1e-3,
    device: str = "cpu",
    save_path: Optional[Union[str, Path]] = None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, List[Dict[str, float]]]:
    """
    Train the DiseaseClassifierCNN using Adam optimizer and CrossEntropyLoss.
    """
    dev = torch.device(device)
    model = model.to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history: Dict[str, List[Dict[str, float]]] = {"train": [], "val": []}
    best_val_acc = -1.0

    for _epoch in range(1, epochs + 1):
        model.train()
        for images, labels in train_loader:
            images = images.to(dev)
            labels = labels.to(dev)

            # Random horizontal flip & shadow/brightness augmentation for shadow-robust training
            if torch.rand(1).item() < 0.5:
                images = torch.flip(images, dims=[3])
            if torch.rand(1).item() < 0.35:
                gain = 0.72 + 0.45 * torch.rand((images.size(0), 1, 1, 1), device=dev)
                images = torch.clamp(images * gain, 0.0, 1.0)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        train_metrics = evaluate_classifier(model, train_loader, dev)
        history["train"].append(train_metrics)

        val_metrics: Optional[Dict[str, float]] = None
        if val_loader is not None:
            val_metrics = evaluate_classifier(model, val_loader, dev)
            history["val"].append(val_metrics)
            current_acc = val_metrics["accuracy"]
        else:
            current_acc = train_metrics["accuracy"]

        if save_path is not None and current_acc >= best_val_acc:
            best_val_acc = current_acc
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names or list(CLASSES_7),
                    "backbone": (
                        "efficientnet_b0"
                        if isinstance(model, EfficientNetDiseaseClassifier)
                        else "cnn"
                    ),
                    "metrics": val_metrics or train_metrics,
                    "train_metrics": train_metrics,
                    "validation_metrics": val_metrics,
                },
                save_path,
            )

    return history
