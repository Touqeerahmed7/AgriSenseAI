# Agrisense AI

Agrisense AI is a six-stage plant-leaf diagnosis application built with PyTorch, OpenCV, and Streamlit. It predicts one of seven tomato, corn, or apple classes, segments visible damage with **U-Net++**, estimates affected leaf area, and presents disease-specific guidance. The app also includes weather and general irrigation information for selected cities in Pakistan.

> **Segmentation model:** Stage 4 uses a nested **U-Net++** model (`DamageSegmentationUNetPlusPlus`) at 96 × 96 resolution. The default pipeline loads `checkpoints/unetplusplus_segmenter.pt` when that checkpoint is available. Otsu-derived masks provide reference masks and are used as a fallback when trained U-Net++ weights are unavailable.

## Supported classes

- Tomato Healthy
- Tomato Bacterial Spot
- Corn Healthy
- Corn Common Rust
- Apple Healthy
- Apple Black Rot
- Apple Cedar Rust

## Pipeline

1. **Leaf candidate detection** — `src/stage1_detector.py` uses HSV/ExG vegetation and contour analysis by default. Optional YOLOv8 weights can be supplied through the pipeline API.
2. **Preprocessing and shadow correction** — `src/stage2_preprocessing.py` resizes the input, denoises it, estimates the leaf foreground using OpenCV color and boundary cues, and selectively enhances shadowed regions. Optional torchvision DeepLabV3 ResNet-50 weights are not required by the default app.
3. **Disease classification** — `src/stage3_classifier.py` uses the 3-block CNN checkpoint (`checkpoints/cnn_classifier.pt`). EfficientNet-B0 is also available when training with the `efficientnet_b0` backbone.
4. **Lesion segmentation** — `src/stage41_unetplusplus.py` runs U-Net++ on the 96 × 96 leaf ROI and produces a binary damage mask. Otsu lesion masks are used as references and as a fallback without trained weights.
5. **Severity estimation** — `src/stage5_severity.py` counts affected pixels within the estimated leaf area and reports the affected-area percentage and grade.
6. **Remedy guidance** — `src/stage6_remedy.py` maps the predicted class and severity to stored cause, symptom, and treatment information. Use this as general guidance; follow local agricultural advice and product labels.

## Requirements

- Python 3.10 or newer
- Packages listed in `requirements.txt`
- The supplied model checkpoints in `checkpoints/`

Create and install a virtual environment on Windows:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you are using the workspace's existing `venv` folder, run commands with `.\venv\Scripts\python.exe` instead.

## Run the application

```powershell
python -m streamlit run streamlit_app.py
```

Or, using the existing workspace environment:

```powershell
.\venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

In the sidebar, choose a built-in sample, upload a JPG/JPEG/PNG, or select **Take a Photo**. Phone camera access requires opening the app over HTTPS and granting browser permission. Standard HTTP on a local network does not allow browser camera capture. Phone photos are rotated according to EXIF orientation and resized before inference.

The weather view uses the Open-Meteo forecast API and does not need an API key. It shows current conditions and a seven-day forecast for Karachi, Lahore, Islamabad, Peshawar, Quetta, and Gilgit. Forecast-based irrigation suggestions are general guidance, not crop-specific prescriptions; check soil moisture and account for crop and growth stage.

## Command-line usage

### Prepare PlantVillage data and Otsu masks

The preparation command clones the required PlantVillage class folders and generates Otsu masks for up to 60 images per class by default:

```powershell
python main.py prepare-data --max-masks-per-class 60
```

The target classes contain 8,613 PlantVillage images in total. The masks are generated for the four diseased classes used to train lesion segmentation.

### Train the classifier and U-Net++

```powershell
python main.py train --max-per-class 60 --cnn-epochs 12 --unet-epochs 15
```

Use `--max-per-class 0` to train with all available images. The command saves the classifier to `checkpoints/cnn_classifier.pt` and the U-Net++ model to `checkpoints/unetplusplus_segmenter.pt`. Use `--backbone efficientnet_b0` to train the optional EfficientNet-B0 classifier.

Training uses deterministic, disjoint 70%/15%/15% train/validation/test splits. After selecting the best validation checkpoint, it calibrates the U-Net++ probability threshold on validation data to maximize Dice while keeping validation pixel accuracy at least as high as the 0.5-threshold baseline. That threshold is saved with the checkpoint and used for inference. It evaluates all three splits and prints accuracy, macro precision, and macro F1 for the classifier, plus pixel accuracy, Dice, segmentation IoU, macro precision, and macro F1 for U-Net++. The results are saved to `outputs/metrics_report.json`.

U-Net++ segmentation scores are measured against the dataset lesion masks; masks generated by this project are Otsu-derived pseudo-labels, not hand-annotated ground truth. YOLOv8 and ResNet-50 DeepLabV3 are optional pipeline components and are not trained by this command, so the report marks them as not evaluated unless a separate labeled training/evaluation workflow is added.

### Predict an image

```powershell
python main.py predict --image data/samples/Apple_Black_Rot_sample.png
```

### Evaluate

```powershell
python main.py evaluate
```

Evaluation reports the pipeline results for diseased crop samples and compares predictions under clean and simulated-shadow conditions.

The evaluation command also tests the saved CNN and U-Net++ checkpoints on the deterministic 15% test split and updates `outputs/metrics_report.json`. It calibrates a U-Net++ threshold from validation data only when the checkpoint's recorded split matches; older checkpoints without a matching split keep the default threshold to avoid possible test leakage. Use the same `--max-per-class` value used for training (the default is `100`; use `0` for all images). Check each model's `test_split_status` in the report.

## Project structure

```text
.
├── checkpoints/
│   ├── cnn_classifier.pt
│   └── unetplusplus_segmenter.pt
├── data/
│   ├── PlantVillage-Dataset/
│   ├── masks/
│   └── samples/
├── outputs/
├── scripts/
│   └── download_plantvillage.py
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── pipeline.py
│   ├── stage1_detector.py
│   ├── stage2_preprocessing.py
│   ├── stage3_classifier.py
│   ├── stage41_unetplusplus.py
│   ├── stage5_severity.py
│   ├── stage6_remedy.py
│   └── weather.py
├── main.py
├── streamlit_app.py
├── pyproject.toml
└── requirements.txt
```
