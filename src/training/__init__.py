"""Training and evaluation modules for strong lens classifiers."""

from src.training.train_cnn_baseline import train_cnn_baseline
from src.training.train_resnet18 import train_resnet18

__all__ = ["train_cnn_baseline", "train_resnet18"]
