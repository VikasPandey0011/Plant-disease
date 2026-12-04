"""Streamlit web UI for Plant Disease Detection Using CNN."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from src.plant_disease.config import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DATA_DIR,
    IMAGE_SIZE,
)
from src.plant_disease.dataset import generate_sample_dataset
from src.plant_disease.predict import PlantDiseasePredictor
from src.plant_disease.train import train_model

st.set_page_config(
    page_title="Plant Disease Detection CNN",
    page_icon="🌿",
    layout="wide",
)


@st.cache_resource
def load_predictor(checkpoint_path: str, mtime: float) -> PlantDiseasePredictor:
    """Cache loaded CNN model per checkpoint path and modification time."""
    _ = mtime
    return PlantDiseasePredictor(checkpoint_path=checkpoint_path)


def list_sample_images(data_dir: Path) -> list[Path]:
    """Find a few sample images from the local dataset directory if present."""
    if not data_dir.exists():
        return []
    samples: list[Path] = []
    for class_dir in sorted(data_dir.iterdir()):
        if class_dir.is_dir():
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
                found = sorted(class_dir.glob(ext))
                if found:
                    samples.append(found[0])
                    break
    return samples


def main() -> None:
    st.title("🌿 Plant Disease Detection Using CNN")
    st.caption(
        "Upload a plant leaf image to classify crop health, inspect Grad-CAM "
        "attention maps, and view treatment recommendations."
    )

    with st.sidebar:
        st.header("Model Settings")
        ckpt_input = st.text_input(
            "Checkpoint Path", value=str(DEFAULT_CHECKPOINT_PATH)
        )
        ckpt_path = Path(ckpt_input)

        enable_gradcam = st.checkbox("Show Grad-CAM Heatmap", value=True)
        cam_alpha = st.slider(
            "Heatmap Opacity", min_value=0.1, max_value=0.85, value=0.45, step=0.05
        )
        top_k = st.slider("Top-K Predictions", min_value=1, max_value=6, value=3)

        st.divider()
        st.subheader("Quick Demo Setup")
        st.write(
            "No trained checkpoint yet? Generate synthetic leaf data and train a "
            "starter CNN locally."
        )
        if st.button("Generate Sample Data & Train CNN", use_container_width=True):
            with st.spinner("Generating synthetic leaves and training CNN..."):
                generate_sample_dataset(
                    output_dir=DEFAULT_DATA_DIR,
                    samples_per_class=30,
                    image_size=IMAGE_SIZE,
                )
                summary = train_model(
                    data_dir=DEFAULT_DATA_DIR,
                    arch="custom",
                    epochs=8,
                    batch_size=16,
                    checkpoint_path=ckpt_path,
                )
            st.success(
                f"Trained! Test accuracy: {summary['test_acc'] * 100:.1f}%"
            )
            st.rerun()

    if not ckpt_path.exists():
        st.warning(
            f"No trained checkpoint found at `{ckpt_path}`. "
            "Use **Generate Sample Data & Train CNN** in the sidebar or run "
            "`python -m src.plant_disease.train --generate-sample-data`."
        )
        return

    predictor = load_predictor(str(ckpt_path), ckpt_path.stat().st_mtime)
    st.sidebar.info(
        f"Loaded `{predictor.arch}` model ({len(predictor.class_names)} classes, "
        f"{predictor.image_size}x{predictor.image_size}px)"
    )

    col_upload, col_sample = st.columns([2, 1])
    with col_upload:
        uploaded = st.file_uploader(
            "Upload a leaf image", type=["png", "jpg", "jpeg", "webp"]
        )
    with col_sample:
        sample_files = list_sample_images(DEFAULT_DATA_DIR)
        sample_labels = ["None"] + [
            f"{p.parent.name} / {p.name}" for p in sample_files
        ]
        selected_label = st.selectbox("Or choose a sample image", sample_labels)

    image_to_predict: Image.Image | None = None
    source_caption = ""

    if uploaded is not None:
        image_to_predict = Image.open(uploaded).convert("RGB")
        source_caption = f"Uploaded: {uploaded.name}"
    elif selected_label != "None":
        idx = sample_labels.index(selected_label) - 1
        selected_path = sample_files[idx]
        image_to_predict = Image.open(selected_path).convert("RGB")
        source_caption = f"Sample: {selected_label}"

    if image_to_predict is None:
        st.info("Upload a leaf photo or select a sample image above to run diagnosis.")
        return

    result = predictor.predict_image(
        image_to_predict,
        top_k=top_k,
        with_gradcam=enable_gradcam,
        cam_alpha=cam_alpha,
    )

    img_col, cam_col, info_col = st.columns([1, 1, 1.3])
    with img_col:
        st.subheader("Input Leaf")
        st.image(image_to_predict, caption=source_caption, use_container_width=True)

    with cam_col:
        st.subheader("Grad-CAM Focus")
        if result.gradcam_overlay is not None:
            st.image(
                result.gradcam_overlay,
                caption="Regions influencing CNN prediction",
                use_container_width=True,
            )
        else:
            st.info("Enable Grad-CAM in the sidebar to view attention overlay.")

    with info_col:
        st.subheader("Diagnosis")
        status_label = "Healthy" if result.info.is_healthy else "Disease Detected"
        if result.info.is_healthy:
            st.success(f"{result.info.display_name} ({result.confidence * 100:.1f}%)")
        else:
            st.error(f"{result.info.display_name} ({result.confidence * 100:.1f}%)")

        st.markdown(f"**Status:** {status_label}")
        st.markdown(f"**Plant:** {result.info.plant}")
        st.markdown(f"**Condition:** {result.info.condition}")
        st.markdown(f"**Observed Symptoms:** {result.info.symptoms}")
        st.markdown(f"**Recommended Action:** {result.info.treatment}")

        st.subheader("Class Probabilities")
        for cls_name, score in result.top_k:
            st.progress(min(1.0, max(0.0, score)), text=f"{cls_name}: {score * 100:.1f}%")


if __name__ == "__main__":
    main()
