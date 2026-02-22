import torch
import torch.nn as nn
import torchvision.models as models

class ResNet50_Classifier(nn.Module):
    """ResNet-50 with Spatial Pyramid Pooling for Floor Count Classification"""
    def __init__(self, num_classes=3):
        super(ResNet50_Classifier, self).__init__()

        self.resnet = models.resnet50(pretrained=True)

        # Freeze Feature Extraction Layers
        #for param in self.resnet.parameters():
        #    param.requires_grad = False  # Prevent updating backbone

        """# V1
        self.resnet.fc = nn.Sequential(
            nn.Linear(2048, 512),  # ResNet50 output features (2048)
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.5),

            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.5),

            nn.Linear(128, num_classes)  # Output: Classification
        )"""

        """# V2
        self.resnet.fc = nn.Sequential(
            nn.Linear(2048, 512),  # ResNet50 output features (2048)
            nn.SiLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 128),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(128, num_classes)  # Output: Classification
        )"""

        # V3
        self.resnet.fc = nn.Sequential(
            nn.Linear(2048, 2048),  # Increased layer width
            nn.BatchNorm1d(2048),  # Normalization helps stabilize deeper layers
            nn.SiLU(),
            # v1
            nn.Dropout(0.5),

            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(),

            # v1 
            nn.Dropout(0.5),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),

            # v1
            nn.Dropout(0,3),

            nn.Linear(512, 512),
            nn.SiLU(),

            nn.Linear(512, 512),  
            nn.SiLU(),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),

            nn.Linear(256, 128),
            nn.SiLU(),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.resnet(x)  # Pass through ResNet backbone & classifier