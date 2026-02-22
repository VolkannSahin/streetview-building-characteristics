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
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from sklearn.preprocessing import LabelEncoder
from models.vgg16_classify import VGG16Classifier
from models.efnetv2s_regressor import EfficientNetV2Regressor  # Import the model
from models.resnet34_regressor import ResNet34Regressor  # Import the model
from models.vgg16_regressor import VGG16Regressor  # Import the model
from models.xception import XceptionRegressor  # Import the model




# ============================
# Configure Logging
# ============================
logging.basicConfig(
    filename="VGG16_floors_adamW_b32_V2_lr0.0001_1layerUnf.txt",  # Log file name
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
        
        # **Target: Class Label (0-9)**???
        label = torch.tensor(self.data.iloc[idx]["label"], dtype=torch.long)
        
        return image, label
    
# ============================
# 2. Read & Split Dataset
# ============================
df = pd.read_excel("(floors-special)pured-buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx")  # Load floors excel dataset
df = df[df["valid_image"] == "Valid"]  # Use only valid images


# ============================
# Start: Encode `objekttyp_fein` labels into numerical values (0-9)
# ============================
# Convert floor numbers to integer and remove fractional values (e.g. 2.5, 3.5)
df = df[~df["etagen"].astype(str).str.contains("\.5")]
df["etagen"] = pd.to_numeric(df["etagen"], errors='coerce').dropna().astype(int)

# Cap floor values at 5 (label '5' = 5 or more floors)
df["etagen_capped"] = df["etagen"].apply(lambda x: x if x < 5 else 5)

# Shift labels to start from 0 (e.g., 1 floor → 0, 2 floors → 1, ..., 5+ → 4)
df["label"] = df["etagen_capped"] - 1
# ============================
# End: Encode `objekttyp_fein` labels into numerical values (0-9)
# ============================



# Split into Train (70%), Validation (20%), Test (20%)
train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42)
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
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

"""# Stronger Augmentation
train_transform = transforms.Compose([
    # Resize to standard input size
    transforms.Resize((224, 224)),

    # Stronger Random Affine Transformations
    transforms.RandomAffine(
        degrees=45,  # Allow up to ±45° rotation
        translate=(0.3, 0.3),  # Allow up to 30% translation
        shear=0.2,  # Stronger shear
        scale=(0.7, 1.3)  # More aggressive zooming
    ),

    # Increase probability of flipping
    transforms.RandomHorizontalFlip(p=0.7),  # 70% chance to flip horizontally
    transforms.RandomVerticalFlip(p=0.3),  # 50% chance to flip vertically

    # More aggressive color jittering
    transforms.ColorJitter(
        brightness=(0.5, 1.5),  # More variation in brightness
        contrast=(0.5, 1.5),  # More variation in contrast
        saturation=(0.5, 1.5),  # Higher saturation variation
        hue=0.2  # Stronger hue shifts
    ),

    # Random Gaussian Blur to simulate motion blur or poor camera focus
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.0))], p=0.3),

    # Random grayscale conversion (some images become grayscale)
    transforms.RandomGrayscale(p=0.2),

    # Random Erasing (introduces occlusions)
    #transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), ratio=(0.3, 3.3)),

    # Convert to Tensor and Normalize
    # transforms.ToTensor(),
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])"""

# Validation & Test should not have augmentations, only resizing & normalization
test_val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============================
# 4. Load Data
# ============================

image_folder = "/Users/volkansahin/Desktop/idp-code/data/(floors-special)street_view_images_valid_pitch10_outdoor_addressfirst_v2/"

train_dataset = BuildingDataset(train_df, image_folder=image_folder, transform=train_transform)
val_dataset = BuildingDataset(val_df, image_folder=image_folder, transform=test_val_transform)
test_dataset = BuildingDataset(test_df, image_folder=image_folder, transform=test_val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# ============================
# 5. Load Pretrained Model
# ============================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
log_print(f"Using device: {device}")

# model = EfficientNetV2Regressor(output_features=1).to(device)
# model = ResNet34Regressor(output_features=1).to(device)
# model = XceptionRegressor(output_features=1).to(device)
# model = VGG16Regressor(num_classes=1).to(device)

model = VGG16Classifier(num_classes=5).to(device)
log_print("Model Architecture:")
log_print(model)  # This will log the model layers

# ============================
# 6. Define Loss Function and Optimizer
# ============================
# criterion = nn.MSELoss()  # MSE (Mean Squared Error)
# criterion = nn.L1Loss()  # MAE
# criterion = nn.SmoothL1Loss(beta=1.0)
criterion = nn.CrossEntropyLoss()  # For classification

# optimizer = optim.Adam(model.regressor.parameters(), lr=0.001, weight_decay=1e-4)
# optimizer = optim.SGD(model.vgg.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4)

log_print(f"Loss Function: {criterion}")
log_print(f"Optimizer: {optimizer}")
for param_group in optimizer.param_groups:
    log_print(f" - Learning Rate: {param_group['lr']}")
    log_print(f" - Weight Decay: {param_group['weight_decay']}")

# Reduce LR when validation loss plateaus

# scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4, verbose=True, min_lr=1e-6)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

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
best_model_filename = "best_VGG16_floors_adamW_b32_V2_lr0.0001_1layerUnf.pth"

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    tr_correct = 0
    tr_total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # Compute Training Accuracy
        predicted = torch.argmax(outputs, dim=1)  # Get class with highest probability
        tr_correct += (predicted == labels).sum().item()
        tr_total += labels.size(0)

    avg_loss = running_loss / len(train_loader)
    train_accuracy = tr_correct / tr_total * 100  # Compute accuracy

    # ============================
    # 8. Validation Step
    # ============================
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            predicted = torch.argmax(outputs, dim=1)  # Get class with highest score
            val_correct += (predicted == labels).sum().item()
            val_total += labels.size(0)

    avg_val_loss = val_loss / len(val_loader)
    val_accuracy = val_correct / val_total * 100  # Compute accuracy

    current_lr = optimizer.param_groups[0]['lr']

    log_print(f"Epoch [{epoch+1}/{epochs}], Training Loss: {avg_loss:.4f}, Training Accuracy: {train_accuracy:.2f}%, Validation Loss: {avg_val_loss:.4f}, Validation Accuracy: {val_accuracy:.2f}%, LR: {current_lr:.6f}")

    # **Step the Scheduler**
    scheduler.step()  # Reduce LR if validation loss does not improve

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
test_correct = 0
test_total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)

        # Compute loss
        loss = criterion(outputs, labels)
        test_loss += loss.item()

        # Compute accuracy
        predicted = torch.argmax(outputs, dim=1)  # Get the class with highest probability
        test_correct += (predicted == labels).sum().item()
        test_total += labels.size(0)


test_loss /= len(test_loader)
test_accuracy = test_correct / test_total * 100  # Convert to percentage

log_print(f"Final Test Loss: {test_loss:.4f}")
log_print(f"Final Test Accuracy: {test_accuracy:.2f}%")
