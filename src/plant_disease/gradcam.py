"""Grad-CAM visual explanation utility for CNN leaf predictions."""

from __future__ import annotations

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Computes Grad-CAM heatmaps for a target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()

    def _save_gradient(
        self,
        _module: nn.Module,
        _grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def close(self) -> None:
        """Remove registered PyTorch hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
    ) -> np.ndarray:
        """Generate a normalized [0, 1] Grad-CAM heatmap matching spatial size."""
        was_training = self.model.training
        self.model.eval()

        try:
            self.model.zero_grad(set_to_none=True)
            tensor = input_tensor.clone().detach().requires_grad_(True)
            logits = self.model(tensor)

            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())

            score = logits[0, class_idx]
            score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

            weights = self._gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * self._activations).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(
                cam,
                size=input_tensor.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam.squeeze().cpu().numpy()
            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            if cam_max - cam_min > 1e-8:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)
            return cam_np.astype(np.float32)
        finally:
            self.model.train(was_training)


def overlay_heatmap(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> Image.Image:
    """Blend a [0, 1] heatmap over a PIL RGB image."""
    rgb = image.convert("RGB")
    heatmap_resized = Image.fromarray((np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8))
    heatmap_resized = heatmap_resized.resize(rgb.size, Image.Resampling.BILINEAR)
    norm_map = np.asarray(heatmap_resized, dtype=np.float32) / 255.0

    cmap = matplotlib.colormaps.get_cmap(colormap_name)
    colored = (cmap(norm_map)[:, :, :3] * 255.0).astype(np.float32)
    base = np.asarray(rgb, dtype=np.float32)

    blended = np.clip((1.0 - alpha) * base + alpha * colored, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)
