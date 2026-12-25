"""Model families behind one interface: ResNet, group-equivariant CNNs (escnn), and ViTs."""

from src.models.base import RotationClassifier
from src.models.factory import build_model

__all__ = ["RotationClassifier", "build_model"]
