# Shadow-Robust Plant Leaf Disease Classification & Semantic Damage Segmentation

A 6-stage deep learning pipeline in PyTorch for **shadow-robust plant leaf disease detection** using **selective image enhancement**, leaf-background segmentation, pixel-level lesion segmentation, severity estimation, and treatment recommendation across **Tomato**, **Corn**, and **Apple** crops using the cloned **PlantVillage** dataset.

---

## System Architecture (6 Stages)

1. **Stage 1 — Object Detection (`src/stage1_detector.py`)**:
   - Detects and crops individual leaf regions of interest (ROI) from field or canopy images using YOLOv8 with HSV/ExG contour fallback.
2. **Stage 2 — Leaf Segmentation, Shadow Detection & Selective Enhancement (`src/stage2_preprocessing.py`)**:
   - Separates the leaf foreground from background clutter using DeepLabV3+ (`deeplabv3_resnet50`) combined with OpenCV CIE LAB/HSV segmentation.
   - Detects cast shadows and uneven illumination on the leaf surface (distinguishing low-luminance shadows from high-$a^*$ necrotic disease lesions).
   - Applies **localized (selective) enhancement** only to shadowed leaf pixels rather than altering the entire image globally.
3. **Stage 3 — Disease Categorization (`src/stage3_classifier.py`)**:
   - Classifies the `256x256x3` background-removed, shadow-compensated leaf ROI into 7 classes (`Tomato Healthy`, `Tomato Bacterial Spot`, `Corn Healthy`, `Corn Common Rust`, `Apple Healthy`, `Apple Black Rot`, `Apple Cedar Rust`) using a 3-block CNN (`DiseaseClassifierCNN`) or `EfficientNet-B0` (`EfficientNetDiseaseClassifier`).
4. **Stage 4 — Damaged Area Segmentation (`src/stage41_unetplusplus.py`)**:
   - Generates binary ground-truth lesion masks via Otsu thresholding (`0` = healthy/black, `1` = damaged/white) and segments damaged tissue on `96x96x3` leaf ROIs using a nested U-Net++ architecture with dense skip connections and a `96x96x1` sigmoid output.
5. **Stage 5 — Severity Estimation (`src/stage5_severity.py`)**:
   - Computes total leaf area via Edge Detection Thresholding and counts damaged lesion pixels:
     $$\text{Percentage of Affected Area} = \left(\frac{\text{Affected Disease Area}}{\text{Total Leaf Area}}\right) \times 100$$
6. **Stage 6 — Remedy Prediction (`src/stage6_remedy.py`)**:
   - Maps the identified disease class and severity percentage/grade (`Healthy`, `Mild`, `Medium`, `Severe`) to the causal pathogen, clinical symptoms, active fungicide/bactericide ingredients, and an actionable treatment plan.

---

## Project Structure

```text
plant_leaf_disease_segmentation/
├── checkpoints/
│   ├── cnn_classifier.pt          # Trained Stage 3 CNN checkpoint
│   └── unetplusplus_segmenter.pt  # Trained Stage 4 U-Net++ checkpoint
├── data/
│   ├── PlantVillage-Dataset/      # Cloned spMohanty/PlantVillage-Dataset git repo (8,613 images)
│   ├── masks/                     # Otsu binary lesion masks (96x96)
│   └── samples/                   # Real PlantVillage sample images for each class
├── outputs/                       # Saved 6-stage diagnostic visualizations
├── scripts/
│   └── download_plantvillage.py   # Git sparse-checkout cloner & Otsu mask builder
├── src/
│   ├── config.py                  # Paths, class mappings, and hyperparameters
│   ├── dataset.py                 # PyTorch classification & segmentation datasets
│   ├── pipeline.py                # End-to-end 6-stage orchestrator & visualizer
│   ├── weather.py                 # Open-Meteo forecasts and general irrigation guidance
│   ├── stage1_detector.py         # Stage 1: YOLOv8 leaf ROI detector
│   ├── stage2_preprocessing.py    # Stage 2: Denoising, CLAHE & DeepLabV3+ background removal
│   ├── stage3_classifier.py       # Stage 3: 3-block CNN disease classifier
│   ├── stage41_unetplusplus.py    # Stage 4: Otsu masks & 96x96 U-Net++ segmenter
│   ├── stage5_severity.py         # Stage 5: Edge detection thresholding & pixel severity calculator
│   └── stage6_remedy.py           # Stage 6: Pathogen, symptom & fungicide remedy predictor
├── main.py                        # Command-line interface
├── streamlit_app.py               # Interactive Streamlit Web UI
├── run_dashboard.bat              # One-click web app launcher (Windows)
├── run_predict.bat                # One-click prediction runner (Windows)
├── run_evaluate.bat               # One-click evaluation suite (Windows)
├── pyproject.toml
└── requirements.txt
```

---

## Usage

### 1. Launch Interactive Streamlit Web App
Launch the interactive browser UI to upload any leaf photo, simulate farm shadows, inspect 6-stage visualizations, download diagnostic reports, or choose **Pakistan weather & irrigation** for current conditions and a seven-day forecast for Karachi, Lahore, Islamabad, Peshawar, Quetta, and Gilgit:
```bash
streamlit run streamlit_app.py
```
*(On Windows, you can also double-click `run_dashboard.bat`)*

On Windows, if you use the included virtual environment, you can start the app with:
```powershell
.\venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

In the sidebar, choose **Take a Photo** to capture a leaf with your device camera, or **Upload Custom Image** to select an existing photo. Phone camera capture requires opening the app over **HTTPS** and granting camera permission; browsers block camera access from ordinary LAN HTTP addresses. The classifier supports Tomato Healthy, Tomato Bacterial Spot, Corn Healthy, Corn Common Rust, Apple Healthy, Apple Black Rot, and Apple Cedar Rust.

The weather dashboard uses the [Open-Meteo forecast API](https://open-meteo.com/) and does not require an API key. Forecasts are cached for 30 minutes. Irrigation suggestions are general weather guidance based on forecast rain and reference evapotranspiration (ET₀), not crop-specific prescriptions; check soil moisture and account for crop and growth stage.

### 2. Clone Dataset & Generate Otsu Masks
Clone the 7 target PlantVillage classes (`8,613` real leaf images) directly from `https://github.com/spMohanty/PlantVillage-Dataset.git` into `data/PlantVillage-Dataset/raw/color` and generate Otsu ground-truth masks:
```bash
python main.py prepare-data --max-masks-per-class 60
```

### 3. Train Stage 3 CNN & Stage 4 U-Net++
```bash
python main.py train --max-per-class 60 --cnn-epochs 12 --unetplusplus-epochs 15
```

### 4. Run 6-Stage Prediction on an Image
```bash
python main.py predict --image data/samples/Apple_Black_Rot_sample.png
```
*(On Windows, you can also double-click `run_predict.bat`)*

### 5. Evaluate Across All Diseased Crops
```bash
python main.py evaluate
```
