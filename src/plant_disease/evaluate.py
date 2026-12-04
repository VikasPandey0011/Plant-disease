"""Evaluation script for trained Plant Disease CNN checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from .config import DEFAULT_CHECKPOINT_PATH, DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR
from .dataset import create_dataloaders
from .model import build_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def save_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    """Save a readable confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax)

    short_names = [name.replace("___", "\n") for name in class_names]
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=short_names,
        yticklabels=short_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    batch_size: int = 32,
) -> dict:
    """Evaluate a checkpoint on the test split and persist metrics and plot."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    class_names: list[str] = ckpt["class_names"]
    image_size = int(ckpt.get("image_size", 128))
    arch = ckpt.get("arch", "custom")

    model = build_model(arch=arch, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    _, _, test_loader, _ = create_dataloaders(
        data_dir=data_dir,
        image_size=image_size,
        batch_size=batch_size,
    )

    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            preds = logits.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())

    acc = float(accuracy_score(y_true, y_pred))
    labels_idx = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"accuracy": round(acc, 5), "report": report}
    (out_dir / "eval_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    save_confusion_matrix(cm, class_names, out_dir / "confusion_matrix.png")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels_idx,
            target_names=class_names,
            zero_division=0,
        )
    )
    print(f"Test accuracy: {acc:.4f}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained plant disease CNN checkpoint."
    )
    parser.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
