import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import vgg16, VGG16_Weights

class VGG16Classifier(nn.Module):
    def __init__(self, num_classes=5, dropout_prob=0.5):
        super(VGG16Classifier, self).__init__()

        # Load Pretrained VGG16 as Feature Extractor
        self.vgg = models.vgg16(weights = VGG16_Weights.IMAGENET1K_V1)

        # Freeze Feature Extractor Layers
        for param in self.vgg.features.parameters():
            param.requires_grad = False 

        """for param in list(self.vgg.features.parameters())[-5:]:  # Last 2 conv layers
            param.requires_grad = True"""


        # Keep the original VGG classifier but change the last layer
        self.vgg.classifier = nn.Sequential(
            nn.Linear(25088, 4096, bias=True),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5, inplace=False),
            nn.Linear(4096, 4096, bias=True),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5, inplace=False),
            nn.Linear(4096, num_classes, bias=True)  # Changed from 1000 to classses_num (5)
        )

        """# V1 Modify Fully Connected Layers
        self.regressor = nn.Sequential(
            nn.Flatten(),  # Flatten (None, 7, 7, 512) -> (None, 25088)

            nn.Linear(25088, 4096),
            nn.ReLU(),
            nn.Dropout(p=dropout_prob),

            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Dropout(p=dropout_prob),

            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Dropout(p=dropout_prob),

            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Dropout(p=dropout_prob),

            nn.Linear(4096, num_classes)  # Output layer (Regression)
        )"""

        """# V2
        self.regressor = nn.Sequential(
            nn.Flatten(),  # Flatten (None, 7, 7, 512) -> (None, 25088)

            nn.Linear(25088, 4096),  # Increased layer width
            nn.LayerNorm(4096),  # Normalization helps stabilize deeper layers
            nn.SiLU(),
            nn.Dropout(0.4),

            nn.Linear(4096, 2048),  # Increased layer width
            nn.LayerNorm(2048),  # Normalization helps stabilize deeper layers
            nn.SiLU(),
            nn.Dropout(0.3),

            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.SiLU(),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),

            nn.Linear(256, 128),
            nn.SiLU(),

            nn.Linear(128, num_classes)  # Output: Building Age
        )"""

        """#V3
        self.regressor = nn.Sequential(
            nn.Flatten(),

            nn.Linear(25088, 8192),  # Gradual reduction
            nn.LayerNorm(8192),
            nn.SiLU(),
            nn.Dropout(0.4),
            ResidualBlock(8192),  # Add Residual Block

            nn.Linear(8192, 4096),
            nn.LayerNorm(4096),
            nn.SiLU(),
            nn.Dropout(0.3),
            ResidualBlock(4096),  # Add Residual Block

            nn.Linear(4096, 2048),
            nn.LayerNorm(2048),
            nn.SiLU(),
            nn.Dropout(0.3),
            ResidualBlock(2048),  # Add Residual Block

            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            ResidualBlock(512),  # Add Residual Block

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),

            nn.Linear(256, 128),
            nn.SiLU(),

            nn.Linear(128, num_classes)
        )"""

        """#v4 (MAIN)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(25088, 8192),  # Gradual reduction
            nn.BatchNorm1d(8192),
            nn.SiLU(),
            nn.Dropout(0.4),

            nn.Linear(8192, 4096),
            nn.BatchNorm1d(4096),
            nn.SiLU(),
            nn.Dropout(0.3),

            nn.Linear(4096, 2048),
            nn.BatchNorm1d(2048),
            nn.SiLU(),
            nn.Dropout(0.3),

            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),

            nn.Linear(128, num_classes)  # Output: Building Age (Regression)
        )"""

        """#last try
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(25088, 4096),  # Gradual reduction
            nn.BatchNorm1d(4096),
            nn.SiLU(),
            nn.Dropout(0.4),

            nn.Linear(4096, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(),
            nn.Dropout(0.3),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(128, num_classes)  # Output: Building Age (Regression)
        )"""

        """#v5
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(25088, 2048),  # Gradual reduction
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Linear(256, num_classes)  # Output: Building Age (Regression)
        )"""

        """#v6
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(25088, 256),  # Gradual reduction
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.5),

            nn.Linear(256, num_classes)  # Output: Building Age (Regression)
        )"""

        """#v6
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(25088, 256),  # Gradual reduction
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.5),

            nn.Linear(256, num_classes)  # Output: Building Age (Regression)
        )"""


        """#v7
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(25088, num_classes),  # Gradual reduction
        )"""

        """# v8 (paper)
        self.regressor = nn.Sequential(
            nn.Flatten(),  # Flatten to match (None, 25088)
            
            nn.Linear(25088, 4096),
            nn.ReLU(),
            nn.Dropout(p=0.6),

            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Dropout(p=0.6),

            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Dropout(p=0.6),

            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Dropout(p=0.6),

            nn.Linear(4096, num_classes)  # Output: 1 (Regression) or num_classes (Classification)
        )"""
        """
        # v9 
        self.regressor = nn.Sequential(
            nn.Flatten(),  # Flatten to match (None, 25088)
            
            nn.Linear(25088, 4096),
            nn.ReLU(),
            nn.Dropout(p=0.7),

            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Dropout(p=0.7),

            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Dropout(p=0.7),

            nn.Linear(4096, num_classes)  # Output: 1 (Regression) or num_classes (Classification)
        )"""
    
    def forward(self, x):
        features = self.vgg.features(x)  # Extract Features

        # Commented this three line out when using self.regressor(features)
        features = self.vgg.avgpool(features) # NEW
        features = torch.flatten(features, 1)  # NEW
        output = self.vgg.classifier(features)  # Use VGG classifier

        #output = self.regressor(features)  # Fully Connected Regression
        return output


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.fc(x)  # Residual Connection