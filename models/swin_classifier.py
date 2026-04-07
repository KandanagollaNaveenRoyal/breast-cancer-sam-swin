import torch.nn as nn
from torchvision.models import swin_t

class SwinClassifier(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.swin = swin_t(weights="DEFAULT")

        in_features = self.swin.head.in_features
        self.swin.head = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.swin(x)