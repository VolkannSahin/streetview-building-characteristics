import torch
import torch.nn as nn
import torchvision.models as models

class EfficientNetV2Regressor(nn.Module):
    def __init__(self, output_features=1):
        super(EfficientNetV2Regressor, self).__init__()
        self.efficientnet = models.efficientnet_v2_s(pretrained=True)  # Load EfficientNetV2-S
        
        # Freeze Feature Extractor
        for param in self.efficientnet.features.parameters():
            param.requires_grad = False
        
        # Modify Classifier for Regression
        self.efficientnet.classifier = nn.Sequential(
            nn.Linear(self.efficientnet.classifier[1].in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, output_features)  # Regression Output (Floor Count)
        )

    def forward(self, x):
        return self.efficientnet(x)
