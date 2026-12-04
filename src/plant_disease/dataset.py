"""Dataset loading, transforms, and synthetic sample leaf generator."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

SAMPLE_CLASSES = (
    "Apple___healthy",
    "Corn___Common_rust",
    "Potato___Late_blight",
    "Tomato___Early_blight",
    "Tomato___Powdery_mildew",
    "Tomato___healthy",
)


class TransformSubset(Dataset):
    """Subset wrapper that applies a dedicated transform without mutating base dataset."""

    def __init__(self, subset: Subset, transform: Callable | None = None) -> None:
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int):
        image, label = self.subset[idx]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def get_transforms(
    image_size: int = IMAGE_SIZE,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Build training (augmented) and evaluation image transforms."""
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def load_datasets(
    data_dir: Path | str,
    image_size: int = IMAGE_SIZE,
    val_split: float = 0.2,
    test_split: float = 0.1,
    seed: int = 42,
) -> tuple[Dataset, Dataset, Dataset, list[str]]:
    """Load train/val/test datasets from either split folders or a single ImageFolder."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    train_tf, eval_tf = get_transforms(image_size=image_size)
    train_dir = root / "train"
    val_dir = root / "val"
    test_dir = root / "test"

    if train_dir.is_dir() and val_dir.is_dir():
        train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
        val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
        test_ds = (
            datasets.ImageFolder(test_dir, transform=eval_tf)
            if test_dir.is_dir()
            else val_ds
        )
        return train_ds, val_ds, test_ds, train_ds.classes

    full_ds = datasets.ImageFolder(root)
    if len(full_ds) == 0:
        raise ValueError(f"No images found inside {root}")

    indices = np.arange(len(full_ds))
    targets = np.array(full_ds.targets)

    holdout_ratio = val_split + test_split
    if not 0 < holdout_ratio < 1:
        raise ValueError("val_split + test_split must be strictly between 0 and 1.")

    train_idx, holdout_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        stratify=targets,
        random_state=seed,
    )

    if test_split > 0:
        relative_test = test_split / holdout_ratio
        val_idx, test_idx = train_test_split(
            holdout_idx,
            test_size=relative_test,
            stratify=targets[holdout_idx],
            random_state=seed,
        )
    else:
        val_idx = holdout_idx
        test_idx = holdout_idx

    train_ds = TransformSubset(Subset(full_ds, train_idx.tolist()), transform=train_tf)
    val_ds = TransformSubset(Subset(full_ds, val_idx.tolist()), transform=eval_tf)
    test_ds = TransformSubset(Subset(full_ds, test_idx.tolist()), transform=eval_tf)
    return train_ds, val_ds, test_ds, full_ds.classes


def create_dataloaders(
    data_dir: Path | str,
    image_size: int = IMAGE_SIZE,
    batch_size: int = 32,
    val_split: float = 0.2,
    test_split: float = 0.1,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Create PyTorch DataLoaders for train, validation, and test splits."""
    train_ds, val_ds, test_ds, classes = load_datasets(
        data_dir=data_dir,
        image_size=image_size,
        val_split=val_split,
        test_split=test_split,
        seed=seed,
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader, classes


def _draw_leaf_base(
    rng: np.random.Generator,
    image_size: int,
    elongated: bool = False,
    base_rgb: tuple[int, int, int] = (52, 138, 56),
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Render a synthetic leaf over a soft natural background."""
    bg_shade = int(rng.integers(195, 232))
    img = Image.new(
        "RGB",
        (image_size, image_size),
        (bg_shade, bg_shade - 4, bg_shade - 10),
    )
    draw = ImageDraw.Draw(img)

    cx = image_size // 2 + int(rng.integers(-6, 7))
    cy = image_size // 2 + int(rng.integers(-6, 7))
    rx = int(image_size * (0.17 if elongated else 0.31))
    ry = int(image_size * (0.42 if elongated else 0.36))
    bbox = (cx - rx, cy - ry, cx + rx, cy + ry)

    r_var = int(rng.integers(-10, 12))
    g_var = int(rng.integers(-15, 16))
    leaf_color = (
        int(np.clip(base_rgb[0] + r_var, 20, 220)),
        int(np.clip(base_rgb[1] + g_var, 40, 230)),
        int(np.clip(base_rgb[2] + r_var, 15, 180)),
    )
    draw.ellipse(bbox, fill=leaf_color, outline=(30, 88, 34), width=2)

    # Central midrib and lateral veins
    vein_color = (
        min(255, leaf_color[0] + 35),
        min(255, leaf_color[1] + 40),
        min(255, leaf_color[2] + 20),
    )
    draw.line([(cx, cy - ry + 6), (cx, cy + ry - 4)], fill=vein_color, width=2)
    for offset in (-0.45, -0.15, 0.15, 0.45):
        vy = int(cy + offset * ry)
        span = int(rx * math.cos(offset * 1.1) * 0.85)
        draw.line([(cx, vy), (cx - span, vy - 8)], fill=vein_color, width=1)
        draw.line([(cx, vy), (cx + span, vy - 8)], fill=vein_color, width=1)

    return img, bbox


def _add_disease_lesions(
    img: Image.Image,
    bbox: tuple[int, int, int, int],
    class_name: str,
    rng: np.random.Generator,
) -> Image.Image:
    """Overlay class-specific disease symptoms onto a synthetic leaf image."""
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    rx = max(1.0, (x1 - x0) / 2.0)
    ry = max(1.0, (y1 - y0) / 2.0)

    def random_point_inside(margin: float = 0.72) -> tuple[int, int]:
        angle = float(rng.uniform(0, 2 * math.pi))
        radius = float(math.sqrt(rng.uniform(0.02, margin)))
        return (
            int(cx + radius * rx * math.cos(angle)),
            int(cy + radius * ry * math.sin(angle)),
        )

    if class_name == "Tomato___Early_blight":
        for _ in range(int(rng.integers(5, 9))):
            px, py = random_point_inside(0.75)
            rad = int(rng.integers(6, 12))
            draw.ellipse(
                (px - rad - 3, py - rad - 3, px + rad + 3, py + rad + 3),
                fill=(206, 184, 48),
            )
            draw.ellipse(
                (px - rad, py - rad, px + rad, py + rad),
                fill=(92, 54, 28),
            )
            inner = max(2, rad // 2)
            draw.ellipse(
                (px - inner, py - inner, px + inner, py + inner),
                fill=(58, 32, 16),
            )
    elif class_name == "Tomato___Powdery_mildew":
        for _ in range(int(rng.integers(6, 11))):
            px, py = random_point_inside(0.8)
            rad = int(rng.integers(7, 15))
            draw.ellipse(
                (px - rad, py - rad, px + rad, py + rad),
                fill=(235, 240, 232),
            )
    elif class_name == "Potato___Late_blight":
        for _ in range(int(rng.integers(4, 7))):
            px, py = random_point_inside(0.88)
            rad_x = int(rng.integers(10, 18))
            rad_y = int(rng.integers(8, 16))
            draw.ellipse(
                (px - rad_x, py - rad_y, px + rad_x, py + rad_y),
                fill=(45, 40, 34),
                outline=(178, 188, 150),
                width=2,
            )
    elif class_name == "Corn___Common_rust":
        for _ in range(int(rng.integers(14, 24))):
            px, py = random_point_inside(0.8)
            draw.ellipse(
                (px - 3, py - 5, px + 3, py + 5),
                fill=(158, 68, 24),
                outline=(212, 145, 58),
            )

    return img.filter(ImageFilter.GaussianBlur(radius=0.5))


def generate_sample_dataset(
    output_dir: Path | str,
    samples_per_class: int = 40,
    image_size: int = IMAGE_SIZE,
    seed: int = 42,
) -> Path:
    """Create a synthetic multi-class leaf dataset for quick end-to-end runs."""
    out_root = Path(output_dir)
    rng = np.random.default_rng(seed)

    palette = {
        "Apple___healthy": (58, 146, 62),
        "Corn___Common_rust": (64, 138, 48),
        "Potato___Late_blight": (54, 128, 52),
        "Tomato___Early_blight": (62, 136, 54),
        "Tomato___Powdery_mildew": (56, 134, 58),
        "Tomato___healthy": (44, 152, 56),
    }

    for class_name in SAMPLE_CLASSES:
        class_dir = out_root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        elongated = class_name.startswith("Corn___")
        for idx in range(samples_per_class):
            img, bbox = _draw_leaf_base(
                rng=rng,
                image_size=image_size,
                elongated=elongated,
                base_rgb=palette[class_name],
            )
            img = _add_disease_lesions(img, bbox, class_name, rng)
            img.save(class_dir / f"sample_{idx:03d}.png")

    return out_root
