"""Configuration, hyperparameters, and disease knowledge base."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "plant_leaves"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "best_model.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

IMAGE_SIZE = 128
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class DiseaseInfo:
    """Human-readable metadata and treatment guidance for a leaf class."""

    display_name: str
    plant: str
    condition: str
    is_healthy: bool
    symptoms: str
    treatment: str


DISEASE_CATALOG: dict[str, DiseaseInfo] = {
    "Apple___Apple_scab": DiseaseInfo(
        display_name="Apple Scab",
        plant="Apple",
        condition="Apple Scab (Venturia inaequalis)",
        is_healthy=False,
        symptoms="Olive-green to dark brown velvety lesions on leaves and fruit.",
        treatment="Prune infected leaves, improve air circulation, and apply sulfur or captan fungicide in early spring.",
    ),
    "Apple___healthy": DiseaseInfo(
        display_name="Apple (Healthy)",
        plant="Apple",
        condition="Healthy",
        is_healthy=True,
        symptoms="Uniform green foliage without spots, curling, or fungal lesions.",
        treatment="No treatment required. Maintain regular watering and balanced fertilization.",
    ),
    "Corn___Common_rust": DiseaseInfo(
        display_name="Corn Common Rust",
        plant="Corn (Maize)",
        condition="Common Rust (Puccinia sorghi)",
        is_healthy=False,
        symptoms="Small, powdery, cinnamon-brown pustules scattered across upper and lower leaf surfaces.",
        treatment="Use rust-resistant hybrids and apply a foliar fungicide if infection spreads early in the season.",
    ),
    "Corn___healthy": DiseaseInfo(
        display_name="Corn (Healthy)",
        plant="Corn (Maize)",
        condition="Healthy",
        is_healthy=True,
        symptoms="Vibrant green blades with no pustules, streaks, or necrosis.",
        treatment="No treatment required. Continue routine crop monitoring.",
    ),
    "Potato___Early_blight": DiseaseInfo(
        display_name="Potato Early Blight",
        plant="Potato",
        condition="Early Blight (Alternaria solani)",
        is_healthy=False,
        symptoms="Dark brown concentric target-like rings on older lower leaves with surrounding yellow halos.",
        treatment="Remove affected foliage, avoid overhead irrigation, rotate crops, and apply chlorothalonil or copper fungicide.",
    ),
    "Potato___Late_blight": DiseaseInfo(
        display_name="Potato Late Blight",
        plant="Potato",
        condition="Late Blight (Phytophthora infestans)",
        is_healthy=False,
        symptoms="Water-soaked dark green to purplish-black lesions with white mold at leaf margins in humid weather.",
        treatment="Destroy severely infected plants immediately and protect healthy plants with approved oomycete fungicides.",
    ),
    "Potato___healthy": DiseaseInfo(
        display_name="Potato (Healthy)",
        plant="Potato",
        condition="Healthy",
        is_healthy=True,
        symptoms="Firm, green compound leaves free of necrotic rings or water-soaked patches.",
        treatment="No treatment required. Keep soil well-drained.",
    ),
    "Tomato___Bacterial_spot": DiseaseInfo(
        display_name="Tomato Bacterial Spot",
        plant="Tomato",
        condition="Bacterial Spot (Xanthomonas spp.)",
        is_healthy=False,
        symptoms="Small, water-soaked dark lesions that turn brown-black with yellow halos and shot-hole appearance.",
        treatment="Remove infected leaves, sanitize tools, avoid working wet plants, and use copper-based bactericides.",
    ),
    "Tomato___Early_blight": DiseaseInfo(
        display_name="Tomato Early Blight",
        plant="Tomato",
        condition="Early Blight (Alternaria solani)",
        is_healthy=False,
        symptoms="Concentric dark brown bullseye spots starting on older leaves, followed by yellowing and leaf drop.",
        treatment="Mulch soil to prevent splash, prune lower leaves, and apply copper or mancozeb fungicide.",
    ),
    "Tomato___Leaf_Mold": DiseaseInfo(
        display_name="Tomato Leaf Mold",
        plant="Tomato",
        condition="Leaf Mold (Passalora fulva)",
        is_healthy=False,
        symptoms="Pale yellow patches on the upper leaf surface with olive-green to grayish velvety mold underneath.",
        treatment="Lower greenhouse humidity, increase spacing and airflow, and apply appropriate fungicide.",
    ),
    "Tomato___Powdery_mildew": DiseaseInfo(
        display_name="Tomato Powdery Mildew",
        plant="Tomato",
        condition="Powdery Mildew",
        is_healthy=False,
        symptoms="White, powdery talcum-like fungal patches on upper leaf surfaces causing yellowing.",
        treatment="Improve airflow, remove heavily coated leaves, and apply sulfur or potassium bicarbonate spray.",
    ),
    "Tomato___healthy": DiseaseInfo(
        display_name="Tomato (Healthy)",
        plant="Tomato",
        condition="Healthy",
        is_healthy=True,
        symptoms="Deep green, turgid leaves with zero lesions, spots, or powdery residue.",
        treatment="No treatment required. Continue balanced watering at the root zone.",
    ),
}


def get_disease_info(class_name: str) -> DiseaseInfo:
    """Return structured disease metadata for any class folder name."""
    if class_name in DISEASE_CATALOG:
        return DISEASE_CATALOG[class_name]

    parts = class_name.split("___", maxsplit=1)
    plant = parts[0].replace("_", " ") if parts else "Plant"
    raw_cond = parts[1] if len(parts) > 1 else class_name
    condition = raw_cond.replace("_", " ").strip()
    is_healthy = "healthy" in condition.lower()

    return DiseaseInfo(
        display_name=f"{plant} - {condition}",
        plant=plant,
        condition=condition,
        is_healthy=is_healthy,
        symptoms=(
            "Healthy leaf appearance."
            if is_healthy
            else "Visible discoloration, lesions, or spots detected on leaf tissue."
        ),
        treatment=(
            "No treatment needed; maintain good watering and nutrition."
            if is_healthy
            else "Isolate affected foliage, avoid overhead watering, and consult local agronomy guidelines for targeted treatment."
        ),
    )
