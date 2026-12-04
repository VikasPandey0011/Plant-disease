"""End-to-end unit and integration tests for Plant Disease Detection CNN."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.plant_disease.config import get_disease_info
from src.plant_disease.dataset import SAMPLE_CLASSES, generate_sample_dataset, load_datasets
from src.plant_disease.evaluate import evaluate_checkpoint
from src.plant_disease.gradcam import GradCAM, overlay_heatmap
from src.plant_disease.model import SUPPORTED_ARCHS, build_model, get_gradcam_target_layer
from src.plant_disease.predict import PlantDiseasePredictor
from src.plant_disease.train import train_model


@pytest.mark.parametrize("arch", SUPPORTED_ARCHS)
def test_model_forward_and_gradcam(arch: str) -> None:
    model = build_model(arch=arch, num_classes=6, pretrained=False)
    x = torch.randn(2, 3, 128, 128)
    logits = model(x)
    assert logits.shape == (2, 6)

    target_layer = get_gradcam_target_layer(model, arch)
    cam = GradCAM(model, target_layer)
    try:
        heatmap = cam.generate(x[:1], class_idx=0)
    finally:
        cam.close()

    assert heatmap.shape == (128, 128)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0

    img = Image.new("RGB", (128, 128), (60, 140, 60))
    blended = overlay_heatmap(img, heatmap)
    assert blended.size == (128, 128)
    assert np.asarray(blended).shape == (128, 128, 3)


def test_disease_info_fallback() -> None:
    info = get_disease_info("Grape___Black_rot")
    assert info.plant == "Grape"
    assert info.is_healthy is False

    healthy = get_disease_info("Grape___healthy")
    assert healthy.is_healthy is True


def test_sample_dataset_train_eval_predict(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ckpt_path = tmp_path / "checkpoints" / "best_model.pt"
    out_dir = tmp_path / "outputs"

    generate_sample_dataset(
        output_dir=data_dir,
        samples_per_class=10,
        image_size=64,
        seed=7,
    )

    train_ds, val_ds, test_ds, classes = load_datasets(
        data_dir=data_dir,
        image_size=64,
        val_split=0.2,
        test_split=0.2,
    )
    assert len(classes) == len(SAMPLE_CLASSES)
    assert len(train_ds) + len(val_ds) + len(test_ds) == 10 * len(SAMPLE_CLASSES)

    summary = train_model(
        data_dir=data_dir,
        arch="custom",
        epochs=2,
        batch_size=8,
        image_size=64,
        checkpoint_path=ckpt_path,
        output_dir=out_dir,
    )
    assert ckpt_path.exists()
    assert (out_dir / "training_history.json").exists()
    assert (out_dir / "training_curves.png").exists()
    assert summary["num_classes"] == len(SAMPLE_CLASSES)

    metrics = evaluate_checkpoint(
        checkpoint_path=ckpt_path,
        data_dir=data_dir,
        output_dir=out_dir,
        batch_size=8,
    )
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert (out_dir / "eval_metrics.json").exists()
    assert (out_dir / "confusion_matrix.png").exists()

    sample_image = next((data_dir / SAMPLE_CLASSES[0]).glob("*.png"))
    predictor = PlantDiseasePredictor(checkpoint_path=ckpt_path)
    result = predictor.predict_image(sample_image, top_k=3, with_gradcam=True)
    assert result.class_name in SAMPLE_CLASSES
    assert 0.0 <= result.confidence <= 1.0
    assert len(result.top_k) == 3
    assert result.gradcam_overlay is not None
