"""Training pipeline and CLI for Plant Disease Detection CNN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from .config import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    IMAGE_SIZE,
)
from .dataset import create_dataloaders, generate_sample_dataset
from .model import SUPPORTED_ARCHS, build_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one training or evaluation epoch and return (loss, accuracy)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += batch_size

    avg_loss = total_loss / max(1, total)
    acc = correct / max(1, total)
    return avg_loss, acc


def save_training_curves(history: list[dict], output_path: Path) -> None:
    """Plot and save loss and accuracy training curves."""
    epochs = [entry["epoch"] for entry in history]
    train_loss = [entry["train_loss"] for entry in history]
    val_loss = [entry["val_loss"] for entry in history]
    train_acc = [entry["train_acc"] for entry in history]
    val_acc = [entry["val_acc"] for entry in history]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, label="Train Loss", marker="o")
    axes[0].plot(epochs, val_loss, label="Val Loss", marker="s")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_acc, label="Train Acc", marker="o")
    axes[1].plot(epochs, val_acc, label="Val Acc", marker="s")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_model(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    arch: str = "custom",
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    image_size: int = IMAGE_SIZE,
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    pretrained: bool = False,
    patience: int = 5,
    seed: int = 42,
) -> dict:
    """Train a CNN model and save the best checkpoint plus training metrics."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, class_names = create_dataloaders(
        data_dir=data_dir,
        image_size=image_size,
        batch_size=batch_size,
        seed=seed,
    )

    model = build_model(
        arch=arch,
        num_classes=len(class_names),
        pretrained=pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    stale_epochs = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_acc)

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

        improved = val_acc > best_val_acc or (
            abs(val_acc - best_val_acc) < 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            stale_epochs = 0
            torch.save(
                {
                    "arch": arch,
                    "class_names": class_names,
                    "image_size": image_size,
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    # Evaluate best checkpoint on test split
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc = run_epoch(model, test_loader, criterion, device)

    summary = {
        "arch": arch,
        "device": str(device),
        "num_classes": len(class_names),
        "class_names": class_names,
        "best_val_acc": round(best_val_acc, 5),
        "test_loss": round(test_loss, 5),
        "test_acc": round(test_acc, 5),
        "checkpoint_path": str(ckpt_path),
        "history": history,
    }
    (out_dir / "training_history.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    save_training_curves(history, out_dir / "training_curves.png")
    print(f"Best checkpoint saved to {ckpt_path} (test_acc={test_acc:.3f})")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a CNN for plant leaf disease detection."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--arch", choices=SUPPORTED_ARCHS, default="custom")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Use ImageNet pretrained weights for mobilenet_v2 or resnet18.",
    )
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--generate-sample-data",
        action="store_true",
        help="Generate synthetic sample leaf images in --data-dir before training.",
    )
    parser.add_argument("--samples-per-class", type=int, default=40)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.generate_sample_data:
        print(f"Generating synthetic sample dataset in {args.data_dir}...")
        generate_sample_dataset(
            output_dir=args.data_dir,
            samples_per_class=args.samples_per_class,
            image_size=args.image_size,
            seed=args.seed,
        )

    train_model(
        data_dir=args.data_dir,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
        checkpoint_path=args.checkpoint_path,
        output_dir=args.output_dir,
        pretrained=args.pretrained,
        patience=args.patience,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
