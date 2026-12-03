"""CNN model architectures for strong gravitational lens finding."""

from src.models.cnn_baseline import (
    CompactResNet,
    ResNetBlock,
    build_cnn_baseline,
)
from src.models.resnet18_baseline import (
    ResNet18Baseline,
    build_resnet18_baseline,
)
from src.models.equivariant_cnn import (
    D4EquivariantResNet,
    build_equivariant_cnn,
)

__all__ = [
    "CompactResNet",
    "ResNetBlock",
    "build_cnn_baseline",
    "ResNet18Baseline",
    "build_resnet18_baseline",
    "D4EquivariantResNet",
    "build_equivariant_cnn",
]

