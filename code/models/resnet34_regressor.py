import torch
import torch.nn as nn
import torchvision.models as models

class ResNet34Regressor(nn.Module):
    def __init__(self, output_features=1):  # Example: 3 outputs (Year, Sqft, Stories)
        super(ResNet34Regressor, self).__init__()
        
        # Load Pretrained ResNet34
        self.resnet = models.resnet34(pretrained=True)

        # Freeze Feature Extractor
        for param in self.resnet.parameters():
            param.requires_grad = False

        # Modify Fully Connected Layer
        self.resnet.fc = nn.Sequential(
            nn.Linear(self.resnet.fc.in_features, 1024),
            nn.BatchNorm1d(1024),  # Helps with normalization and stable learning
            nn.ReLU(),
            nn.Dropout(0.5),  # Slightly less dropout

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(256, output_features)  # output
        )

    def forward(self, x):
        return self.resnet(x)
