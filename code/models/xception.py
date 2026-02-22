import torch
import torch.nn as nn
import timm  # Import timm for Xception

class XceptionRegressor(nn.Module):
    def __init__(self, output_features=1):
        super(XceptionRegressor, self).__init__()

        # Load Pretrained Xception Model
        self.xception = timm.create_model("xception", pretrained=True)

        # Freeze Feature Extraction Layers
        for param in self.xception.parameters():
            param.requires_grad = False  # Freeze convolutional layers

        print(self.xception)

        # Modify Fully Connected Layer for Regression
        self.xception.fc = nn.Sequential(
            nn.Linear(self.xception.num_features, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            
            nn.Linear(128, output_features)  # Final classification output
        )

    def forward(self, x):
        return self.xception(x)