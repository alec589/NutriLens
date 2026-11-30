"""Network definition for the original 309-class CWFood MobileNetV2 checkpoint (used by classifier.py)."""

from pathlib import Path

from torch import nn


ASSET_DIR = Path(__file__).resolve().parent / "weights" / "cwfood309"
MODEL_NAME = "MobileNetV2 · 309 food classes"


def conv_block(in_channels, out_channels, kernel, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU6(inplace=True),
    )


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion):
        super().__init__()
        hidden = in_channels * expansion
        self.residual = stride == 1 and in_channels == out_channels
        # This checkpoint includes the expansion convolution even in the first block.
        self.conv = nn.Sequential(
            *conv_block(in_channels, hidden, 1),
            *conv_block(hidden, hidden, 3, stride, groups=hidden),
            nn.Conv2d(hidden, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, features):
        transformed = self.conv(features)
        return features + transformed if self.residual else transformed


class MobileNetV2(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        layers = [conv_block(3, 32, 3, stride=2)]
        in_channels = 32
        for expansion, out_channels, count, stride in (
            (1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2),
            (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1),
        ):
            for index in range(count):
                layers.append(InvertedResidual(in_channels, out_channels, stride if index == 0 else 1, expansion))
                in_channels = out_channels
        self.features = nn.Sequential(*layers, conv_block(in_channels, 1280, 1), nn.AvgPool2d(7))
        self.classifier = nn.Sequential(nn.Dropout(), nn.Linear(1280, num_classes))

    def forward(self, images):
        return self.classifier(self.features(images).flatten(1))
