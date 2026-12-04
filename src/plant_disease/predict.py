"""Inference utilities and CLI for Plant Disease Detection CNN."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from .config import DEFAULT_CHECKPOINT_PATH, IMAGE_SIZE, DiseaseInfo, get_disease_info
from .dataset import get_transforms
from .gradcam import GradCAM, overlay_heatmap
from .model import build_model, get_gradcam_target_layer


@dataclass
class PredictionResult:
    """Structured prediction output for a single leaf image."""

    class_name: str
    confidence: float
    info: DiseaseInfo
    top_k: list[tuple[str, float]]
    gradcam_overlay: Image.Image | None = None


class PlantDiseasePredictor:
    """Loads a trained CNN checkpoint and runs leaf disease inference."""

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
        device: str | None = None,
    ) -> None:
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at {ckpt_path}. Train a model first."
            )

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)

        self.arch: str = ckpt.get("arch", "custom")
        self.class_names: list[str] = list(ckpt["class_names"])
        self.image_size: int = int(ckpt.get("image_size", IMAGE_SIZE))

        self.model = build_model(
            arch=self.arch,
            num_classes=len(self.class_names),
            pretrained=False,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        _, self.transform = get_transforms(image_size=self.image_size)

    def predict_image(
        self,
        image: Image.Image | Path | str,
        top_k: int = 3,
        with_gradcam: bool = False,
        cam_alpha: float = 0.45,
    ) -> PredictionResult:
        """Predict disease class and optional Grad-CAM overlay for an image."""
        pil_image = (
            image.convert("RGB")
            if isinstance(image, Image.Image)
            else Image.open(image).convert("RGB")
        )
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1)[0]

        k = min(max(1, top_k), len(self.class_names))
        top_probs, top_indices = torch.topk(probs, k=k)
        ranked = [
            (self.class_names[int(idx)], float(prob))
            for prob, idx in zip(top_probs.cpu(), top_indices.cpu())
        ]
        best_class, best_conf = ranked[0]
        best_idx = int(top_indices[0].item())

        overlay = None
        if with_gradcam:
            target_layer = get_gradcam_target_layer(self.model, self.arch)
            cam = GradCAM(self.model, target_layer)
            try:
                heatmap = cam.generate(tensor, class_idx=best_idx)
                overlay = overlay_heatmap(pil_image, heatmap, alpha=cam_alpha)
            finally:
                cam.close()

        return PredictionResult(
            class_name=best_class,
            confidence=best_conf,
            info=get_disease_info(best_class),
            top_k=ranked,
            gradcam_overlay=overlay,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict plant leaf disease from a single image."
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to leaf image.")
    parser.add_argument(
        "--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT_PATH
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--gradcam-out",
        type=Path,
        default=None,
        help="Optional path to save Grad-CAM overlay image.",
    )
    args = parser.parse_args()

    predictor = PlantDiseasePredictor(checkpoint_path=args.checkpoint_path)
    result = predictor.predict_image(
        args.image,
        top_k=args.top_k,
        with_gradcam=args.gradcam_out is not None,
    )

    if args.gradcam_out is not None and result.gradcam_overlay is not None:
        args.gradcam_out.parent.mkdir(parents=True, exist_ok=True)
        result.gradcam_overlay.save(args.gradcam_out)

    payload = {
        "class_name": result.class_name,
        "display_name": result.info.display_name,
        "plant": result.info.plant,
        "condition": result.info.condition,
        "is_healthy": result.info.is_healthy,
        "confidence": round(result.confidence, 4),
        "symptoms": result.info.symptoms,
        "treatment": result.info.treatment,
        "top_k": [
            {"class_name": name, "confidence": round(score, 4)}
            for name, score in result.top_k
        ],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
