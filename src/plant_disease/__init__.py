"""Plant Disease Detection Using CNN package."""

from .config import DISEASE_CATALOG, IMAGE_SIZE, get_disease_info
from .model import PlantDiseaseCNN, build_model

__all__ = [
    "DISEASE_CATALOG",
    "IMAGE_SIZE",
    "PlantDiseaseCNN",
    "build_model",
    "get_disease_info",
]
