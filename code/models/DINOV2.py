import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import mean_absolute_error
import os
import logging
from transformers import AutoModel

# ============================
# Define Model with Frozen DINOv2
# ============================
class DINOv2(nn.Module):
    def __init__(self, num_classes=2, dinov2_model="facebook/dinov2-base", dropout_rate=0.5):
        super(DINOv2, self).__init__()

        # Load pretrained DINOv2 model
        self.dinov2 = AutoModel.from_pretrained(dinov2_model)

        # Freeze all layers of DINOv2
        for param in self.dinov2.parameters():
            param.requires_grad = False
        
        """# Unfreeze the last `num_unfreeze` transformer blocks
        for param in self.dinov2.encoder.layer[-1:].parameters():
            param.requires_grad = True"""

        """# More complex regression head (DEF, V1)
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

            nn.Linear(128, num_classes)  # Output: Building Age (Regression)
        )"""

        # V2
        # More complex regression head (More Robust)
        self.regressor = nn.Sequential(
            nn.Linear(768, 1024),  
            nn.LayerNorm(1024),  # LayerNorm instead of BatchNorm
            nn.SiLU(),
            #nn.Dropout(0.5),  # Increased dropout
            nn.Dropout(dropout_rate),

            # Residual Block
            ResidualBlock(1024),

            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            #nn.Dropout(0.4),
            nn.Dropout(dropout_rate),

            # Residual Block (CHANGE HERE)
            # ResidualBlock(512),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            #nn.Dropout(0.3),
            nn.Dropout(dropout_rate),

            nn.Linear(256, 128),
            nn.SiLU(),
            #nn.Dropout(0.2),
            nn.Dropout(dropout_rate),

            nn.Linear(128, num_classes)  # Output
        )

        """# More simple regression head (DEF, V3)
        self.regressor = nn.Sequential(
            nn.Linear(768, 1024),  # Increase layer width
            nn.LayerNorm(1024),  # Normalize activations
            nn.SiLU(),  # Swish activation (more expressive than ReLU)
            nn.Dropout(dropout_rate),

            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(256, 128),
            nn.SiLU(),

            nn.Linear(128, num_classes)  # Output: Building Age (Regression)
        )"""

    def forward(self, x):
        features = self.dinov2(x)["last_hidden_state"][:, 0, :]  # Extract CLS Token and make contiguous
        output = self.regressor(features)
        return output
    
# ============================
# Define Residual Block
# ============================
class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim):
        super(ResidualBlock, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),  # Stabilize activations
            nn.SiLU(),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        return x + self.layer(x)  # Residual connection