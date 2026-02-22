import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from PIL import Image
import pandas as pd
import logging
from transformers import ViTModel, ViTFeatureExtractor
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.google_vit import Google_ViT


# ============================
# Configure Logging
# ============================
logging.basicConfig(
    filename="google_vit_base_patch16_224_in21k_year_maeSmooth_adamW_cmplxV2_b64.txt",  # Log file name
    level=logging.INFO,  # Log level
    format="%(asctime)s - %(levelname)s - %(message)s"
)

def log_print(message):
    """Logs the message and prints it to the console."""
    logging.info(message)
    print(message)

# ============================
# 1. Load Dataset
# ============================

# Load ViT feature extractor
feature_extractor = ViTFeatureExtractor.from_pretrained("google/vit-base-patch16-224-in21k")

class BuildingDataset(Dataset):
    def __init__(self, dataframe, image_folder, transform=None):
        self.data = dataframe
        self.image_folder = image_folder
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = os.path.join(self.image_folder, self.data.iloc[idx]["Image_File"])
        image = Image.open(img_name)
        
        if self.transform:
            image = self.transform(image)
        
        # Use ViTFeatureExtractor instead of torchvision transforms
        inputs = feature_extractor(images=image, return_tensors="pt")  
        image = inputs["pixel_values"].squeeze(0)  # Remove batch dim
        
        # Target: Number of floors (Regression Task)
        years = torch.tensor(self.data.iloc[idx]["baujahr"], dtype=torch.float32)
        
        return image, years
    
# ============================
# 2. Read & Split Dataset
# ============================
df = pd.read_excel("pured-buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx")  # Load dataset
df = df[df["valid_image"] == "Valid"]  # Use only valid images

# Split into Train (80%), Validation (10%), Test (10%)
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)  # 10% val, 10% test

log_print(f"Training samples: {len(train_df)}")
log_print(f"Validation samples: {len(val_df)}")
log_print(f"Test samples: {len(test_df)}")

# ============================
# 3. Define Image Transformations
# ============================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomAffine(
        degrees=0,  # No rotation
        translate=(0.1, 0.1),  # Width and height shift range
        shear=0.01,  # Shear range
        scale=(0.9, 1.1)  # Zoom range
    ),
    transforms.RandomHorizontalFlip(p=0.5),  # Flip with 50% probability
    transforms.ColorJitter(brightness=(0.8, 1.2)),  # Brightness adjustment
])

# Validation & Test should not have augmentations, only resizing & normalization
test_val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
])

# ============================
# 4. Load Data
# ============================

image_folder = "/Users/volkansahin/Desktop/idp-code/data/street_view_images_valid_pitch10_outdoor_addressfirst_v2/"

train_dataset = BuildingDataset(train_df, image_folder=image_folder, transform=train_transform)
val_dataset = BuildingDataset(val_df, image_folder=image_folder, transform=test_val_transform)
test_dataset = BuildingDataset(test_df, image_folder=image_folder, transform=test_val_transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)


# ============================
# 5. Load Pretrained Model
# ============================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
log_print(f"Using device: {device}")

model = Google_ViT(num_classes=1).to(device)

# ============================
# 6. Define Loss Function and Optimizer
# ============================
# criterion = nn.MSELoss()  # MSE (Mean Squared Error)
# criterion = nn.L1Loss()  # MAE
criterion = nn.SmoothL1Loss(beta=1.0)
# optimizer = optim.Adam(model.regressor.parameters(), lr=0.001, weight_decay=1e-4)
# optimizer = optim.SGD(model.regressor.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)

log_print(f"Loss Function: {criterion}")
log_print(f"Optimizer: {optimizer}")
for param_group in optimizer.param_groups:
    log_print(f" - Learning Rate: {param_group['lr']}")
    log_print(f" - Weight Decay: {param_group['weight_decay']}")
# Reduce LR when validation loss plateaus

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)

log_print(f"Scheduler: {scheduler.__class__.__name__}")
if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
    log_print(f" - Mode: {scheduler.mode}")
    log_print(f" - Factor: {scheduler.factor}")
    log_print(f" - Patience: {scheduler.patience}")
    log_print(f" - Min LR: {scheduler.min_lrs}")
elif isinstance(scheduler, optim.lr_scheduler.StepLR):
    log_print(f" - Step Size: {scheduler.step_size}")
    log_print(f" - Gamma: {scheduler.gamma}")
elif isinstance(scheduler, optim.lr_scheduler.CosineAnnealingLR):
    log_print(f" - T_max: {scheduler.T_max}")
    log_print(f" - Eta_min: {scheduler.eta_min}")

# ============================
# 7. Training Loop
# ============================
epochs = 100
patience = 10
best_loss = float("inf")
early_stop_count = 0
best_model_filename = "best_google_vit_base_patch16_224_in21k_year_maeSmooth_adamW_cmplxV2_b64.pth"

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for images, years in train_loader:
        images, years = images.to(device), years.to(device)

        optimizer.zero_grad()
        outputs = model(images).squeeze(1)  # Remove extra dimensions
        loss = criterion(outputs, years)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    # ============================
    # 8. Validation Step
    # ============================
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, years in val_loader:
            images, years = images.to(device), years.to(device)
            outputs = model(images).squeeze(1)
            val_loss += criterion(outputs, years).item()

    avg_val_loss = val_loss / len(val_loader)

    current_lr = optimizer.param_groups[0]['lr']

    log_print(f"Epoch [{epoch+1}/{epochs}], Training Loss: {avg_loss:.4f}, Validation Loss: {avg_val_loss:.4f}, LR: {current_lr:.6f}")

    # **Step the Scheduler**
    scheduler.step(avg_val_loss)  # Reduce LR if validation loss does not improve

    # Early Stopping
    if avg_val_loss < best_loss:
        best_loss = avg_val_loss
        early_stop_count = 0
        torch.save(model.state_dict(), best_model_filename)  # Save best model
    else:
        early_stop_count += 1

    if early_stop_count >= patience:
        log_print("Early stopping triggered.")
        break

# ============================
# 9. Load the Best Model for Prediction
# ============================
model.load_state_dict(torch.load(best_model_filename))
model.eval()

# ============================
# 10. Evaluate on Test Set
# ============================
test_loss = 0.0
with torch.no_grad():
    for images, years in test_loader:
        images, years = images.to(device), years.to(device)
        outputs = model(images).squeeze(1)
        test_loss += criterion(outputs, years).item()

test_loss /= len(test_loader)
log_print(f"Final Test Loss: {test_loss:.4f}")
