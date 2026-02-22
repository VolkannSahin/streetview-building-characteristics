import torch
import torch.nn as nn
import torchvision.transforms as transforms
from transformers import ViTModel, ViTFeatureExtractor

class Google_ViT(nn.Module):
    def __init__(self, num_classes=5, dropout_rate=0.4, model_name="google/vit-base-patch16-224-in21k"):
        super(Google_ViT, self).__init__()

        # Load Pretrained ViT Model
        self.vit = ViTModel.from_pretrained(model_name)

        # Freeze all layers in ViT (optional)
        for param in self.vit.parameters():
            param.requires_grad = False
        
        """# Cmplx_v1
        for param in self.vit.encoder.layer[-2:].parameters():  # Unfreeze last 2 layers
            param.requires_grad = True"""

        """# Cmplx_v2
        for param in self.vit.encoder.layer[-3:].parameters():  # Unfreeze the last layer
            param.requires_grad = True"""

        """# Regression Head (MLP on top of CLS Token)
        self.regressor = nn.Sequential(
            nn.Linear(768, 1024),  # Increase layer width
            nn.BatchNorm1d(1024),  # Normalize activations
            nn.SiLU(),  # Swish activation (more expressive than ReLU)
            nn.Dropout(0.4),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(256, 128),
            nn.SiLU(),
            
            nn.Linear(128, num_classes)
        )"""

        """self.regressor = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )"""

        """# Regression/Classification Head (More Complex MLP on top of CLS Token)
        # Cmplx_v1
        self.regressor = nn.Sequential(
            nn.Linear(768, 2048),  # Increased layer width
            nn.LayerNorm(2048),  # Normalization helps stabilize deeper layers
            nn.SiLU(),
            #nn.Dropout(0.4), v1

            #v2
            nn.Dropout(0.5),

            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            #nn.Dropout(0.3), v1 

            #v2
            nn.Dropout(0.4),


            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            #nn.Dropout(0.2), v1 
            #v2
            nn.Dropout(0.3),

            # **Residual Connection Block**
            nn.Linear(512, 512),
            nn.SiLU(),

            #v2
            nn.Dropout(0.2),

            nn.Linear(512, 512),  
            nn.SiLU(),

            #v2
            nn.Dropout(0.1),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),

            nn.Linear(256, 128),
            nn.SiLU(),

            nn.Linear(128, num_classes)
        )"""

        # Regression Head (More Complex MLP on top of CLS Token)
        # Cmplx_v2
        self.regressor = nn.Sequential(
            nn.Linear(768, 2048),  # Increased layer width
            nn.LayerNorm(2048),  # Normalization helps stabilize deeper layers
            nn.SiLU(),
            nn.Dropout(0.4),

            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Dropout(0.3),

            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.SiLU(),

            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),

            nn.Linear(256, 128),
            nn.SiLU(),

            # Output: For Building Age (Regression): 1 
            nn.Linear(128, num_classes)  
        )

        """# V3
        self.regressor = nn.Sequential(
            nn.Linear(768, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Dropout(0.5),  # More dropout in middle layers

            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.4),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.3),  # Increased dropout at lower layers

            nn.Linear(256, 128),
            nn.SiLU(),

            nn.Linear(128, num_classes)
        )"""

        """# V4
        self.regressor = nn.Sequential(
            nn.Linear(768, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Dropout(0.5),  # More dropout in middle layers

            nn.Linear(1024, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.5),  # Increased dropout at lower layers

            nn.Linear(128, num_classes)
        )"""

        """# V5
        self.regressor = nn.Sequential(
            nn.Linear(768, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Dropout(0.7),  # More dropout in middle layers

            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.6),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.5),  # Increased dropout at lower layers

            nn.Linear(256, 128),
            nn.SiLU(),

            nn.Linear(128, num_classes)
        )"""

    def forward(self, x):
        features = self.vit(x).last_hidden_state[:, 0, :]  # Extract CLS Token
        output = self.regressor(features)
        return output