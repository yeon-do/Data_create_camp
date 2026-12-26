"""ResNet-18 classifier and focal loss."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from config import NUM_CLASSES


def build_classifier(num_classes=NUM_CLASSES):
    """ResNet-18 from random weights: the competition did not allow pretrained weights."""
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_feature_extractor(model):
    """Keep the layers up to layer4 and return the flattened feature map (25,088 values)."""
    return nn.Sequential(*list(model.children())[:-2], nn.Flatten())


class FocalLoss(nn.Module):
    """Cross entropy that gives less weight to easy examples, used for the class imbalance."""

    def __init__(self, alpha=0.8, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        return (self.alpha * (1 - torch.exp(-ce)) ** self.gamma * ce).mean()
