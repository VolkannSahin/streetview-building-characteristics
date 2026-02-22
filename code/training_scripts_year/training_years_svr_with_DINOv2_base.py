import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import numpy as np
import pandas as pd
import joblib
import os
import logging
from PIL import Image

# ============================
# Configure Logging
# ============================
logging.basicConfig(
    filename="svr_with_dinov2_vitb14.txt",  # Log file name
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
        image = Image.open(img_name).convert("RGB")  # Ensure 3 channels
        
        if self.transform:
            image = self.transform(image)

        # Target: Construction Year
        year = torch.tensor(self.data.iloc[idx]["baujahr"], dtype=torch.float32)

        return image, year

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
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============================
# 4. Load Data
# ============================

image_folder = "/Users/volkansahin/Desktop/idp-code/data/street_view_images_valid_pitch10_outdoor_addressfirst_v2/"

train_dataset = BuildingDataset(train_df, image_folder=image_folder, transform=transform)
val_dataset = BuildingDataset(val_df, image_folder=image_folder, transform=transform)
test_dataset = BuildingDataset(test_df, image_folder=image_folder, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ============================
# 5. Load Pretrained DINOv2 Model
# ============================
device = torch.device("cpu")
log_print(f"Using device: {device}")

# Load DINOv2-base from Hugging Face
dinov2 = AutoModel.from_pretrained("facebook/dinov2-base").to(device)
dinov2.eval()  # Set to evaluation mode

# ============================
# 6. Extract Features from DINOv2
# ============================
def extract_features(loader):
    features, years = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            # Forward pass through DINO
            outputs = dinov2(images)

            # Extract CLS token embeddings (Global Image Representation)
            outputs = outputs["last_hidden_state"][:, 0, :]  # CLS Token

            outputs = outputs.cpu().numpy()
            features.extend(outputs)
            years.extend(labels.numpy())

    return np.array(features), np.array(years)

# Extract features from Train, Validation & Test sets
X_train, y_train = extract_features(train_loader)
X_val, y_val = extract_features(val_loader)
X_test, y_test = extract_features(test_loader)

# ============================
# 7. Normalize features using StandardScaler
# ============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# ============================
# 8. Train SVR with Validation Monitoring
# ============================
best_val_loss = float("inf")
early_stop_patience = 10
patience_counter = 0
best_svr = None

# Try different values for C
for C in [0.1, 1, 10, 100, 1000, 10000, 100000]:
    svr = SVR(C=C, kernel="rbf", gamma="scale")
    svr.fit(X_train_scaled, y_train)

    # Evaluate on Validation Set
    y_val_pred = svr.predict(X_val_scaled)
    val_mae = mean_absolute_error(y_val, y_val_pred)
    log_print(f"SVR with C={C}, Validation MAE: {val_mae:.2f} years")

    # Save the best model
    if val_mae < best_val_loss:
        best_val_loss = val_mae
        best_svr = svr
        patience_counter = 0  # Reset early stopping counter
    else:
        patience_counter += 1

    # Early stopping condition
    if patience_counter >= early_stop_patience:
        log_print("Early stopping triggered.")
        break

log_print(f"Best Model Selected (C={best_svr.C}) with Validation MAE: {best_val_loss:.2f} years")

# Save the best model & scaler
joblib.dump(best_svr, "best_svr_with_dinov2_vitb14_model.pkl")
joblib.dump(scaler, "scaler_svr_with_dinov2_vitb14.pkl")

# ============================
# 9. Final Evaluation on Test Set
# ============================
y_test_pred = best_svr.predict(X_test_scaled)
test_mae = mean_absolute_error(y_test, y_test_pred)
log_print(f"Final Test MAE: {test_mae:.2f} years")