"""A lightweight CNN baseline trained from scratch."""

from torch import Tensor, nn

from src.models.registry import register_model


@register_model("simple_cnn")
class SimpleCNN(nn.Module):
    """Classify RGB images with three convolutional blocks."""

    def __init__(self, num_classes: int = 2) -> None:
        """Initialize the baseline with randomly initialized weights.

        Args:
            num_classes: Number of output logits per image.
        """
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, images: Tensor) -> Tensor:
        """Compute class logits.

        Args:
            images: RGB image batch shaped (batch, 3, height, width).

        Returns:
            Unnormalized scores shaped (batch, num_classes).
        """
        return self.classifier(self.features(images).flatten(1))
