import torch
import torch.nn as nn
import torchvision.models as models

class VGG16Regressor(nn.Module):
    def __init__(self, num_classes=1, dropout_prob=0.5):
        super(VGG16Regressor, self).__init__()

        # Load Pretrained VGG16 as Feature Extractor
        self.vgg = models.vgg16(pretrained=True)

        # Freeze Feature Extractor Layers
        for param in self.vgg.features.parameters():
            param.requires_grad = False 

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

            nn.Linear(128, num_classes)  # Output: Building Age (Regression)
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

        """#v4
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(25088, 8192),  # Gradual reduction
            # nn.BatchNorm1d(8192),
            nn.SiLU(),
            nn.Dropout(0.4),

            nn.Linear(8192, 4096),
            # nn.BatchNorm1d(4096),
            nn.SiLU(),
            nn.Dropout(0.3),

            nn.Linear(4096, 2048),
            # nn.BatchNorm1d(2048),
            nn.SiLU(),
            nn.Dropout(0.3),

            nn.Linear(2048, 1024),
            # nn.BatchNorm1d(1024),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(1024, 512),
            # nn.BatchNorm1d(512),
            nn.SiLU(),

            nn.Linear(512, 256),
            # nn.BatchNorm1d(256),
            nn.SiLU(),

            nn.Linear(256, 128),
            # nn.BatchNorm1d(128),
            nn.SiLU(),

            nn.Linear(128, num_classes)  # Output: Building Age (Regression)
        )"""

        #v5
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(25088, 2048),  # Gradual reduction
            # nn.BatchNorm1d(2048),
            nn.ReLU(),
            # nn.Dropout(0.4),

            nn.Linear(2048, 512),
            # nn.BatchNorm1d(512),
            nn.ReLU(),
            # nn.Dropout(0.3),

            nn.Linear(512, 256),
            # nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Linear(256, num_classes)  # Output: Building Age (Regression)
        )
    
    

    def forward(self, x):
        features = self.vgg.features(x)  # Extract Features
        output = self.regressor(features)  # Fully Connected Regression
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