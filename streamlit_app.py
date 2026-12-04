"""
Streamlit Web Application for Shadow-Robust Plant Leaf Disease Classification
and Semantic Damage Segmentation (6-Stage Pipeline).
Smart Irrigation Guidance for Pakistan Cities via Open-Meteo API.
Author: Touqeer Ahmed
"""

import sys
import os
from datetime import date
from pathlib import Path
import io

# Setup path so imports from src work seamlessly
ROOT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ROOT_DIR / "plant_leaf_disease_segmentation"
if PROJECT_DIR.exists() and (PROJECT_DIR / "src").exists():
    sys.path.insert(0, str(PROJECT_DIR))
    WORKSPACE_DIR = PROJECT_DIR
else:
    sys.path.insert(0, str(ROOT_DIR))
    WORKSPACE_DIR = ROOT_DIR

# Set Matplotlib non-interactive backend & writable temp cache
os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "/tmp"), "mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import streamlit as st
import numpy as np
import cv2
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import CHECKPOINTS_DIR, CLASSES_7, DATA_DIR, OUTPUTS_DIR
from src.pipeline import PlantDiseasePipeline, resolve_device
from src.stage2_preprocessing import apply_synthetic_shadow
from src.weather import (
    PAKISTAN_CITIES,
    describe_weather_code,
    fetch_city_forecast,
    irrigation_suggestion,
    seven_day_forecast,
)

# Streamlit Page Config
st.set_page_config(
    page_title="AgriSense AI",
    page_icon='🌿',
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom styling for readable cards and navigation in light and dark themes.
st.markdown("""
<style>
    [data-testid="stMain"] .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .st-key-main_navigation [role="radiogroup"] {
        gap: 0.35rem;
        padding: 0.3rem;
        border: 1px solid rgba(128, 150, 135, 0.3);
        border-radius: 0.9rem;
        background: var(--secondary-background-color);
    }
    .st-key-main_navigation [role="radio"] {
        min-height: 2.6rem;
        padding: 0.45rem 0.9rem;
        border-radius: 0.65rem;
        transition: background-color 120ms ease, color 120ms ease;
    }
    .st-key-main_navigation [role="radio"][aria-checked="true"],
    .st-key-main_navigation [role="radio"][aria-checked="true"]:hover,
    .st-key-main_navigation [role="radio"][aria-checked="true"][data-focused="true"] {
        background: #176b48 !important;
        color: #ffffff !important;
        border: 1px solid #55ad7d !important;
        box-shadow: 0 2px 8px rgba(13, 74, 48, 0.2) !important;
    }
    .st-key-main_navigation [role="radio"]:focus-visible {
        outline: 2px solid #55ad7d;
        outline-offset: 2px;
    }
    .page-hero {
        padding: 1.35rem 1.6rem;
        margin: 0.3rem 0 1.25rem;
        border: 1px solid rgba(128, 150, 135, 0.28);
        border-radius: 1.1rem;
        background: linear-gradient(115deg, rgba(23, 107, 72, 0.18), rgba(23, 107, 72, 0.035));
    }
    .page-eyebrow {
        color: #55ad7d;
        font-size: 0.76rem;
        font-weight: 750;
        letter-spacing: 0.11em;
        text-transform: uppercase;
    }
    .page-title {
        margin: 0.35rem 0 0.25rem;
        color: var(--text-color);
        font-size: clamp(1.7rem, 3vw, 2.35rem);
        font-weight: 750;
        line-height: 1.15;
    }
    .page-description {
        max-width: 62rem;
        margin: 0;
        color: var(--text-color);
        opacity: 0.78;
        font-size: 1rem;
        line-height: 1.55;
    }
    .metric-card {
        display: flex;
        min-width: 0;
        min-height: 145px;
        flex-direction: column;
        justify-content: space-between;
        gap: 0.65rem;
        padding: 1.15rem;
        border: 1px solid rgba(128, 150, 135, 0.3);
        border-radius: 1rem;
        background: var(--secondary-background-color);
        color: var(--text-color);
        box-shadow: 0 5px 18px rgba(15, 35, 25, 0.07);
    }
    .metric-label {
        color: var(--text-color);
        font-size: 0.86rem;
        font-weight: 650;
        opacity: 0.72;
    }
    .metric-value {
        min-width: 0;
        color: var(--text-color);
        font-size: clamp(1.25rem, 1.8vw, 1.7rem);
        font-weight: 750;
        line-height: 1.2;
        overflow-wrap: anywhere;
        white-space: normal;
    }
    .metric-detail {
        display: block;
        color: var(--text-color);
        font-size: 0.86rem;
        line-height: 1.4;
        opacity: 0.78;
        overflow-wrap: anywhere;
    }
    .badge-healthy { color: #2e7d32; }
    .badge-mild { color: #f9a825; }
    .badge-medium { color: #ef6c00; }
    .badge-severe { color: #c62828; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        border-bottom-color: rgba(128, 150, 135, 0.28);
    }
    .stTabs [data-baseweb="tab"] {
        min-height: 2.8rem;
        border-radius: 0.7rem 0.7rem 0 0;
        padding: 0.55rem 0.85rem;
        font-weight: 600;
    }
    .stTabs [data-testid="stTab"][aria-selected="true"] {
        color: #55ad7d !important;
    }
    .stTabs .react-aria-SelectionIndicator {
        background-color: #55ad7d !important;
    }
    .feature-title {
        color: var(--text-color);
        font-size: 1.05rem;
        font-weight: 700;
    }
    @media (max-width: 700px) {
        .page-hero {
            padding: 1.1rem;
        }
        .metric-card {
            min-height: 125px;
            padding: 0.9rem;
        }
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Initializing PyTorch 6-Stage Pipeline...")
def load_pipeline():
    """Cache the heavy pipeline models in memory."""
    device = resolve_device("auto")
    pipeline = PlantDiseasePipeline(
        cnn_weights=CHECKPOINTS_DIR / "cnn_classifier.pt",
        unet_weights=CHECKPOINTS_DIR / "unetplusplus_segmenter.pt",
        device=device,
        selective_enhancement=True,
    )
    return pipeline, device


def get_sample_images_dict():
    """Discover available sample images in data/samples."""
    samples_dir = WORKSPACE_DIR / "data" / "samples"
    samples = {}
    if samples_dir.exists():
        for p in sorted(samples_dir.glob("*.png")):
            label = p.stem.replace("_sample", "").replace("_", " ")
            samples[label] = p
    return samples


def uploaded_image_to_rgb(uploaded_file: io.BytesIO) -> np.ndarray:
    """Decode an uploaded or camera-captured image with orientation applied."""
    try:
        with Image.open(uploaded_file) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            return np.asarray(image).copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        message = "The selected file is not a readable JPG, JPEG, or PNG image."
        raise ValueError(message) from exc


def render_page_intro(eyebrow: str, title: str, description: str) -> None:
    """Render a consistent title panel for each primary app section."""
    st.markdown(
        f'<section class="page-hero">'
        f'<div class="page-eyebrow">{eyebrow}</div>'
        f'<div class="page-title">{title}</div>'
        f'<p class="page-description">{description}</p>'
        f"</section>",
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=1800, show_spinner=False)
def load_city_forecast(city):
    """Cache each city's forecast for 30 minutes."""
    return fetch_city_forecast(city)


def render_weather_dashboard():
    """Display current conditions and a seven-day forecast for Pakistan cities."""
    render_page_intro(
        "Weather and irrigation",
        "Local conditions, clearer decisions",
        "Current conditions and daily forecasts for Karachi, Lahore, Islamabad, "
        "Peshawar, Quetta, and Gilgit. Times are local to Pakistan."
    )
    if st.button("Refresh forecast"):
        load_city_forecast.clear()
        st.rerun()

    forecasts = {}
    errors = {}
    with st.spinner("Loading weather forecasts..."):
        for city in PAKISTAN_CITIES:
            try:
                forecasts[city] = load_city_forecast(city)
            except (RuntimeError, ValueError) as exc:
                errors[city] = str(exc)

    st.subheader("Current conditions")
    city_columns = st.columns(3)
    for index, city in enumerate(PAKISTAN_CITIES):
        with city_columns[index % len(city_columns)]:
            with st.container(border=True):
                st.subheader(city)
                if city in errors:
                    st.error(errors[city])
                    continue

                data = forecasts[city]
                current = data["current"]
                daily = data["daily"]
                st.metric("Current temperature", f"{current['temperature_2m']:.1f} °C")
                st.caption(
                    f"{describe_weather_code(int(current['weather_code']))} · "
                    f"Feels like {current['apparent_temperature']:.1f} °C"
                )
                high_low = st.columns(2)
                high_low[0].caption("Today's high")
                high_low[0].write(f"{daily['temperature_2m_max'][0]:.1f} °C")
                high_low[1].caption("Today's low")
                high_low[1].write(f"{daily['temperature_2m_min'][0]:.1f} °C")
                st.caption(
                    f"Rain: {daily['precipitation_sum'][0]:.1f} mm "
                    f"({daily['precipitation_probability_max'][0]}% chance) · "
                    f"Humidity: {current['relative_humidity_2m']}% · "
                    f"Wind: {current['wind_speed_10m']:.1f} km/h"
                )
                today_advice = irrigation_suggestion(
                    float(daily["precipitation_sum"][0] or 0),
                    int(daily["precipitation_probability_max"][0] or 0),
                    float(daily["et0_fao_evapotranspiration"][0] or 0),
                    float(daily["temperature_2m_max"][0]),
                )
                st.write(f"**Irrigation:** {today_advice}")

    st.subheader("Next seven days")
    selected_city = st.selectbox("Choose a city", list(PAKISTAN_CITIES))
    if selected_city in errors:
        st.warning(f"Seven-day forecast is unavailable: {errors[selected_city]}")
        return

    forecast = seven_day_forecast(forecasts[selected_city])
    dates = [pd.to_datetime(day["date"]) for day in forecast]
    temperature_chart = pd.DataFrame(
        {
            "High (°C)": [day["temperature_max_c"] for day in forecast],
            "Low (°C)": [day["temperature_min_c"] for day in forecast],
        },
        index=dates,
    )
    st.line_chart(
        temperature_chart,
        alt=f"Daily high and low temperatures for {selected_city} over the next seven days",
    )

    rain_chart = pd.DataFrame(
        {"Precipitation (mm)": [day["precipitation_mm"] for day in forecast]},
        index=dates,
    )
    st.bar_chart(
        rain_chart,
        alt=f"Forecast daily precipitation for {selected_city} over the next seven days",
    )

    forecast_table = pd.DataFrame(
        [
            {
                "Date": pd.to_datetime(day["date"]).strftime("%a, %b %d"),
                "Weather": describe_weather_code(day["weather_code"]),
                "High (°C)": day["temperature_max_c"],
                "Low (°C)": day["temperature_min_c"],
                "Rain (mm)": day["precipitation_mm"],
                "Rain chance": f"{day['precipitation_probability']}%",
                "Reference ET₀ (mm)": day["et0_mm"],
                "Irrigation suggestion": day["irrigation"],
            }
            for day in forecast
        ]
    )
    st.dataframe(
        forecast_table,
        hide_index=True,
        alt=f"Seven-day weather and irrigation guidance for {selected_city}",
    )
    st.caption(
        "ET₀ is reference evapotranspiration, not a crop-specific water requirement. "
        "Use these general suggestions with local soil-moisture readings, crop type "
        "and growth stage; do not irrigate solely from a forecast."
    )
    st.caption(
        "Weather source: [Open-Meteo](https://open-meteo.com/), forecast API. "
        "Forecast values can change as new model runs become available."
    )


def render_header():
    """Render the shared app header and top-level navigation."""
    with st.container(border=True):
        brand_column, menu_column = st.columns([1.1, 2])
        with brand_column:
            st.markdown("### AgriSense AI")
            st.caption("Leaf diagnosis and field guidance")
        with menu_column:
            selected_view = st.segmented_control(
                "Main menu",
                ["Diagnosis", "Weather & Irrigation", "About"],
                default="Diagnosis",
                label_visibility="collapsed",
                key="main_navigation",
                width="stretch",
            )
    return selected_view or "Diagnosis"


def render_footer():
    """Render the shared copyright and developer credit."""
    st.markdown(
        f'<div style="text-align:center; color:#6b7280; font-size:0.75rem; '
        f'line-height:1.2; margin:0; padding:0.25rem 0;">'
        f'© {date.today().year} Plant Health AI · Developed by Touqeer Ahmed'
        f"</div>",
        unsafe_allow_html=True,
    )


def main():
    selected_view = render_header()
    if selected_view == "Weather & Irrigation":
        render_weather_dashboard()
        render_footer()
        return
    if selected_view == "About":
        render_page_intro(
            "About",
            "Plant health, from image to insight",
            "A practical diagnostic workflow for common apple, corn, and tomato leaf conditions.",
        )
        st.write(
            "Plant Health AI analyzes a leaf photo, estimates visible damage, "
            "and presents treatment guidance. The weather section adds local "
            "forecast context for selected cities in Pakistan."
        )
        feature_columns = st.columns(3)
        feature_content = [
            (
                "Diagnosis",
                "Classifies seven supported apple, corn, and tomato conditions, "
                "then estimates lesion area and severity.",
            ),
            (
                "Weather",
                "Shows current conditions and a seven-day forecast for six cities "
                "in Pakistan.",
            ),
            (
                "Irrigation guidance",
                "Uses forecast rain and reference evapotranspiration as general "
                "context, not as a crop-specific prescription.",
            ),
        ]
        for column, (title, description) in zip(feature_columns, feature_content):
            with column:
                with st.container(border=True):
                    st.markdown(f'<div class="feature-title">{title}</div>', unsafe_allow_html=True)
                    st.write(description)
        st.subheader("Supported diagnosis classes")
        st.write(" · ".join(CLASSES_7))
        render_footer()
        return

    render_page_intro(
        "Diagnosis",
        "Leaf health assessment",
        "Choose a sample leaf, upload a photo, or capture one with your device camera to review the diagnosis and damage analysis.",
    )
    pipeline, compute_device = load_pipeline()

    # Sidebar
    st.sidebar.title("Diagnosis controls")
    st.sidebar.markdown(f"**Compute Device:** `{compute_device.upper()}`")

    input_mode = st.sidebar.radio(
        "Choose Input Source:",
        ["Built-in Sample Leaves", "Upload Custom Image", "Take a Photo"],
        index=0,
    )

    samples = get_sample_images_dict()
    selected_image_rgb = None
    image_name = "leaf_image"

    if input_mode == "Built-in Sample Leaves":
        if samples:
            chosen_label = st.sidebar.selectbox("Select Sample Crop Leaf:", list(samples.keys()), index=0)
            sample_path = samples[chosen_label]
            bgr = cv2.imread(str(sample_path))
            if bgr is not None:
                selected_image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image_name = sample_path.stem
        else:
            st.sidebar.warning("No sample images found in data/samples.")
    else:
        if input_mode == "Take a Photo":
            st.sidebar.caption(
                "On a phone, open this app over HTTPS and allow camera access."
            )
            uploaded_file = st.sidebar.camera_input(
                "Take a leaf photo",
                help="Frame one leaf clearly and capture it in good light.",
                resolution="1080p",
            )
        else:
            uploaded_file = st.sidebar.file_uploader(
                "Upload Leaf Image (JPG, JPEG, PNG):",
                type=["jpg", "jpeg", "png"],
            )
        if uploaded_file is not None:
            try:
                selected_image_rgb = uploaded_image_to_rgb(uploaded_file)
                image_name = Path(uploaded_file.name).stem or "leaf_photo"
            except ValueError as exc:
                st.sidebar.error(str(exc))

    st.sidebar.markdown("---")
    st.sidebar.subheader("Shadow robustness")
    simulate_shadow = st.sidebar.checkbox("Simulate Farm Cast Shadow", value=False)
    shadow_mode = "none"
    shadow_strength = 0.55

    if simulate_shadow:
        shadow_mode = st.sidebar.selectbox(
            "Shadow Geometry / Pattern:",
            ["directional", "canopy", "uneven"],
            index=0,
            format_func=lambda s: s.capitalize() + " Shadow",
        )
        shadow_strength = st.sidebar.slider(
            "Shadow Attenuation Intensity:",
            min_value=0.20,
            max_value=0.85,
            value=0.55,
            step=0.05,
        )

    st.sidebar.markdown("---")
    enable_selective = st.sidebar.checkbox(
        "Selective Shadow Enhancement",
        value=True,
        help="Distinguishes low-luminance shadows from high-a* necrotic lesions and enhances only shadowed pixels without distorting healthy tissue.",
    )

    if selected_image_rgb is None:
        st.info("Select or upload a plant leaf image in the sidebar to begin analysis.")
        render_footer()
        return

    # Apply synthetic shadow if requested
    active_input_rgb = selected_image_rgb.copy()
    if simulate_shadow and shadow_mode != "none":
        active_input_rgb, _ = apply_synthetic_shadow(
            selected_image_rgb, mode=shadow_mode, shadow_strength=shadow_strength, seed=42
        )

    # Run Pipeline
    pipeline.stage2.selective_enhancement = enable_selective
    with st.spinner("Processing through 6-stage deep learning pipeline..."):
        result = pipeline.run(active_input_rgb)

    # Top Metric Banner
    grade_color = {
        "Healthy": "badge-healthy",
        "Mild": "badge-mild",
        "Medium": "badge-medium",
        "Severe": "badge-severe",
    }.get(result.severity.severity_grade, "badge-healthy")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Primary diagnosis</div>'
            f'<div class="metric-value {grade_color}">{result.classification.class_name}</div>'
            f'<small class="metric-detail">Confidence: {result.classification.confidence*100:.1f}%</small></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Condition severity</div>'
            f'<div class="metric-value {grade_color}">{result.severity.severity_grade}</div>'
            f'<small class="metric-detail">{result.severity.severity_percentage:.2f}% affected area</small></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Damaged tissue</div>'
            f'<div class="metric-value">{result.severity.affected_disease_pixels} px</div>'
            f'<small class="metric-detail">Out of {result.severity.total_leaf_pixels:,} leaf pixels</small></div>',
            unsafe_allow_html=True,
        )
    with c4:
        shadow_pct = result.preprocessed.shadow_fraction * 100.0
        sh_color = "badge-mild" if shadow_pct > 20 else "badge-healthy"
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Shadow coverage</div>'
            f'<div class="metric-value {sh_color}">{shadow_pct:.1f}%</div>'
            f'<small class="metric-detail">{"Selectively enhanced" if enable_selective else "Global CLAHE"}</small></div>',
            unsafe_allow_html=True,
        )

    st.write("")

    # Multi-tab Stage Deep Dive
    tab_overview, tab_s1_s2, tab_s3_cls, tab_s4_seg, tab_remedies = st.tabs([
        "Diagnostic overview",
        "Leaf and shadow processing",
        "Classification",
        "Lesion and severity",
        "Treatment plan",
    ])

    # TAB 1: Complete 5-panel Diagnostic Overview
    with tab_overview:
        st.subheader("Six-stage diagnostic overview")
        col_v1, col_v2, col_v3, col_v4, col_v5 = st.columns(5)
        with col_v1:
            st.image(result.yolo_annotated_rgb, caption="Stage 1: Leaf detection", width="stretch")
        with col_v2:
            st.image(result.preprocessed.roi_rgb_256, caption="Stage 2: Leaf preprocessing", width="stretch")
        with col_v3:
            st.image(result.preprocessed.roi_rgb_96, caption=f"Stage 3: {result.classification.class_name}", width="stretch")
        with col_v4:
            st.image(result.segmentation.binary_mask_96 * 255, caption="Stage 4: Lesion mask", width="stretch")
        with col_v5:
            overlay = result.preprocessed.roi_rgb_96.copy()
            overlay[result.segmentation.binary_mask_96 > 0] = [255, 30, 30]
            st.image(overlay, caption=f"Stage 5: {result.severity.severity_percentage:.2f}% severity", width="stretch")

        # Download Report Figure
        temp_fig_path = WORKSPACE_DIR / "outputs" / f"temp_{image_name}.png"
        pipeline.save_visualization(result, temp_fig_path)
        with open(temp_fig_path, "rb") as f:
            st.download_button(
                label="Download high-resolution diagnostic report",
                data=f.read(),
                file_name=f"{image_name}_diagnosis_report.png",
                mime="image/png",
                width="content",
            )
        if temp_fig_path.exists():
            try:
                temp_fig_path.unlink()
            except Exception:
                pass

    # TAB 2: Leaf detection and shadow processing
    with tab_s1_s2:
        st.subheader("Leaf detection and shadow compensation")
        c_raw, c_denoise, c_mask, c_enh = st.columns(4)
        with c_raw:
            st.image(result.input_rgb, caption="Input image", width="stretch")
        with c_denoise:
            st.image(result.preprocessed.denoised_rgb, caption="Noise-reduced image", width="stretch")
        with c_mask:
            st.image(result.preprocessed.leaf_mask_256 * 255, caption="Leaf foreground mask", width="stretch")
        with c_enh:
            st.image(result.preprocessed.enhanced_rgb, caption="Shadow-enhanced image", width="stretch")

        st.markdown("""
        **How selective shadow enhancement works**
        1. Analyzes the **CIE LAB** space ($L^*$ luminance channel vs. $a^*$ necrotic lesion chrominance).
        2. Shadows exhibit reduced luminance but neutral green-yellow chrominance, whereas fungal/bacterial lesions display high positive $a^*$ (brownish-red necrotic hue).
        3. Localized enhancement is **restricted to shadowed pixels only**, preventing over-saturation or distortion of healthy leaf tissue.
        """)

    # TAB 3: Classification Probabilities
    with tab_s3_cls:
        st.subheader("Predicted disease class")
        st.write(f"`{result.classification.class_name}` · Confidence: `{result.classification.confidence * 100:.2f}%`")
        
        # Display probabilities bar chart
        probs = result.classification.probabilities
        if probs:
            import pandas as pd
            df_probs = pd.DataFrame(
                list(probs.items()),
                columns=["Disease Class", "Confidence"]
            ).sort_values("Confidence", ascending=True)
            df_probs["Percentage"] = df_probs["Confidence"] * 100.0
            st.bar_chart(df_probs.set_index("Disease Class")["Percentage"])

    # TAB 4: Semantic Damage Segmentation & Severity
    with tab_s4_seg:
        st.subheader("Lesion segmentation and severity")
        cs1, cs2, cs3 = st.columns(3)
        with cs1:
            st.image(result.preprocessed.roi_rgb_96, caption="Preprocessed leaf", width="stretch")
        with cs2:
            st.image(result.segmentation.binary_mask_96 * 255, caption="Predicted lesion mask", width="stretch")
        with cs3:
            overlay = result.preprocessed.roi_rgb_96.copy()
            overlay[result.segmentation.binary_mask_96 > 0] = [255, 35, 35]
            st.image(overlay, caption=f"Damage overlay ({result.severity.severity_grade})", width="stretch")

        m = result.segmentation.metrics_vs_otsu
        st.markdown("#### Segmentation Accuracy vs. Ground-Truth Reference")
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("Pixel Accuracy", f"{m['accuracy']*100:.2f}%")
        mc2.metric("Mean IoU", f"{m['iou']:.4f}")
        mc3.metric("Dice (F1)", f"{m['dice_coef']:.4f}")
        mc4.metric("Precision", f"{m['precision']:.4f}")
        mc5.metric("Recall", f"{m['recall']:.4f}")

        st.markdown(f"""
        **Severity Computation:**
        $$\\text{{Percentage of Affected Area}} = \\left(\\frac{{{result.severity.affected_disease_pixels}\\text{{ px}}}}{{{result.severity.total_leaf_pixels}\\text{{ px}}}}\\right) \\times 100 = {result.severity.severity_percentage:.2f}\\%$$
        **Grade Assigned:** `{result.severity.severity_grade}`
        """)

    # TAB 5: Stage 6 Remedy & Action Plan
    with tab_remedies:
        st.subheader("Cause and treatment guidance")
        st.markdown(f"### Biological cause\n{result.remedy.cause}")
        
        col_sym, col_rem = st.columns(2)
        with col_sym:
            st.markdown("### Common symptoms")
            for sym in result.remedy.symptoms:
                st.markdown(f"- {sym}")
        with col_rem:
            st.markdown("### Treatment options")
            for rem in result.remedy.remedies:
                st.markdown(f"- {rem}")

        st.info(f"**Action plan based on severity**\n\n{result.remedy.severity_action_plan}")

    render_footer()


if __name__ == "__main__":
    main()
