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
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, precision_recall_fscore_support, confusion_matrix
from torch.utils.data import WeightedRandomSampler
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================
# Configure Logging
# ============================
logging.basicConfig(
    filename="googleViT_btype_ReducedClasses_Res_Office_Weighted_Loss_and_Batches_adamW_b64_V2_lr0.0001_NoUnf.txt",  # Log file name
    level=logging.INFO,  # Log level
    format="%(asctime)s - %(levelname)s - %(message)s"
)

def log_print(message):
    """Logs the message and prints it to the console."""
    logging.info(message)
    print(message)

def plot_confusion_matrix(y_true, y_pred, class_names, title="Confusion Matrix", save_path=None):
    """
    Plot and optionally save confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        log_print(f"Confusion matrix saved to: {save_path}")
    
    plt.close()  # Close to free memory
    
    # Log confusion matrix in text format
    log_print(f"\n{title}:")
    log_print("Confusion Matrix (rows=actual, cols=predicted):")
    log_print(f"{'':>12} {class_names[0]:>12} {class_names[1]:>12}")
    for i, class_name in enumerate(class_names):
        log_print(f"{class_name:>12} {cm[i,0]:>12d} {cm[i,1]:>12d}")
    
    return cm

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
        
        # **Target: Binary Class Label (0=office, 1=residential)**
        label = torch.tensor(self.data.iloc[idx]["label"], dtype=torch.long)
        
        return image, label
    
# ============================
# 2. Read & Split Dataset
# ============================
df = pd.read_excel("(ZFH_to_DHH)pured-buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx")  # Load dataset
df = df[df["valid_image"] == "Valid"]  # Use only valid images


# ============================
# Start: Encode `objekttyp_fein` labels into binary classification (residential vs office)
# ============================

# Define the mapping function
def classify_building_type(objekttyp_fein):
    residential_types = ['DHH', 'EFH', 'RH']
    if objekttyp_fein in residential_types:
        return 'residential'
    else:
        return 'office'

# Apply the classification
df['building_category'] = df['objekttyp_fein'].apply(classify_building_type)

# Encode the binary labels (residential=1, office=0)
label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["building_category"])

# Print the mapping for verification
log_print("Label Encoding Mapping:")
log_print(f"office -> {label_encoder.transform(['office'])[0]}")
log_print(f"residential -> {label_encoder.transform(['residential'])[0]}")

# Create dynamic class names mapping from label encoder
class_names = label_encoder.classes_.tolist()  # ['office', 'residential']
log_print(f"Class names in order: {class_names}")

# Show distribution of classes
class_distribution = df['building_category'].value_counts()
log_print(f"Class Distribution:")
log_print(f"Office: {class_distribution.get('office', 0)}")
log_print(f"Residential: {class_distribution.get('residential', 0)}")

# Show some examples of the mapping
log_print("\nSample mappings:")
sample_mapping = df[['objekttyp_fein', 'building_category', 'label']].drop_duplicates().sort_values('objekttyp_fein')
for _, row in sample_mapping.iterrows():
    log_print(f"{row['objekttyp_fein']} -> {row['building_category']} -> {row['label']}")
# ============================
# End: Encode `objekttyp_fein` labels into numerical values (0-9)
# ============================



# Split into Train (80%), Validation (10%), Test (10%) with stratification
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df['label'])

log_print(f"Training samples: {len(train_df)}")
log_print(f"Validation samples: {len(val_df)}")
log_print(f"Test samples: {len(test_df)}")

# Check class distribution in splits
log_print("Class distribution in splits:")
for split_name, split_df in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
    split_dist = split_df['building_category'].value_counts()
    office_pct = split_dist.get('office', 0) / len(split_df) * 100
    residential_pct = split_dist.get('residential', 0) / len(split_df) * 100
    log_print(f"{split_name}: Office={split_dist.get('office', 0)} ({office_pct:.1f}%), Residential={split_dist.get('residential', 0)} ({residential_pct:.1f}%)")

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
])"""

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

# ============================
# Handle Class Imbalance with WeightedRandomSampler
# ============================
# Calculate sample weights for balanced sampling
train_labels = train_df['label'].values
class_counts = np.bincount(train_labels)
log_print(f"Training class counts: Office={class_counts[0]}, Residential={class_counts[1]}")

# Compute sample weights (inverse of class frequency)
class_weights = 1.0 / class_counts
sample_weights = class_weights[train_labels]

# Create WeightedRandomSampler
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

log_print(f"Using WeightedRandomSampler with class weights: Office={class_weights[0]:.4f}, Residential={class_weights[1]:.4f}")

train_loader = DataLoader(train_dataset, batch_size=64, sampler=sampler)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)


# ============================
# 5. Load Pretrained Model
# ============================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
log_print(f"Using device: {device}")

model = Google_ViT(num_classes=2, dropout_rate=0.5).to(device)
# model = ViT_Regression().to(device)
log_print("Model Architecture:")
log_print(model)  # This will log the model layers

# ============================
# 6. Define Loss Function and Optimizer
# ============================
# Compute class weights for loss function
unique_labels = np.unique(train_labels)
class_weights_loss = compute_class_weight('balanced', classes=unique_labels, y=train_labels)
class_weights_tensor = torch.tensor(class_weights_loss, dtype=torch.float32).to(device)

log_print(f"Class weights for loss function: Office={class_weights_loss[0]:.4f}, Residential={class_weights_loss[1]:.4f}")

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)  # Weighted CrossEntropyLoss
optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-3)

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
patience = 20
best_loss = float("inf")
early_stop_count = 0
best_model_filename = "best_googleViT_btype_ReducedClasses_Res_Office_Weighted_Loss_and_Batches_adamW_b64_V2_lr0.0001_NoUnf.pth"

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    tr_correct = 0
    tr_total = 0
    tr_office_count = 0
    tr_residential_count = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        # Monitor batch composition
        batch_office = (labels == 0).sum().item()
        batch_residential = (labels == 1).sum().item()
        tr_office_count += batch_office
        tr_residential_count += batch_residential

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
    
    # Log batch composition for first epoch to verify balanced sampling
    if epoch == 0:
        log_print(f"Training batch composition - Office: {tr_office_count}, Residential: {tr_residential_count}")
        log_print(f"Training batch percentages - Office: {tr_office_count/tr_total*100:.1f}%, Residential: {tr_residential_count/tr_total*100:.1f}%")

    # ============================
    # 8. Validation Step
    # ============================
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    val_predictions = []
    val_true_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            predicted = torch.argmax(outputs, dim=1)  # Get class with highest score
            val_correct += (predicted == labels).sum().item()
            val_total += labels.size(0)
            
            # Store for per-class metrics
            val_predictions.extend(predicted.cpu().numpy())
            val_true_labels.extend(labels.cpu().numpy())

    avg_val_loss = val_loss / len(val_loader)
    val_accuracy = val_correct / val_total * 100  # Compute accuracy
    
    # Calculate per-class metrics for validation
    val_precision, val_recall, val_f1, _ = precision_recall_fscore_support(val_true_labels, val_predictions, average=None, zero_division=0)

    current_lr = optimizer.param_groups[0]['lr']

    log_print(f"Epoch [{epoch+1}/{epochs}], Training Loss: {avg_loss:.4f}, Training Accuracy: {train_accuracy:.2f}%, Validation Loss: {avg_val_loss:.4f}, Validation Accuracy: {val_accuracy:.2f}%, LR: {current_lr:.6f}")
    log_print(f"Val Metrics - {class_names[0]}: P={val_precision[0]:.3f}, R={val_recall[0]:.3f}, F1={val_f1[0]:.3f} | {class_names[1]}: P={val_precision[1]:.3f}, R={val_recall[1]:.3f}, F1={val_f1[1]:.3f}")
    
    # Add confusion matrix for validation every 10 epochs or if it's the last epoch
    if (epoch + 1) % 10 == 0 or epoch == epochs - 1 or early_stop_count >= patience - 1:
        plot_confusion_matrix(val_true_labels, val_predictions, class_names, 
                            title=f"Validation Confusion Matrix - Epoch {epoch+1}",
                            save_path=f"val_confusion_matrix_epoch_{epoch+1}.png")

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
# 10. Evaluate on Test Set with Detailed Metrics
# ============================
test_loss = 0.0
test_correct = 0
test_total = 0
all_predictions = []
all_labels = []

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
        
        # Store predictions and labels for detailed metrics
        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

test_loss /= len(test_loader)
test_accuracy = test_correct / test_total * 100  # Convert to percentage

log_print(f"Final Test Loss: {test_loss:.4f}")
log_print(f"Final Test Accuracy: {test_accuracy:.2f}%")

# Detailed classification report
class_names = ['office', 'residential']
report = classification_report(all_labels, all_predictions, target_names=class_names, digits=4)
log_print("Detailed Classification Report:")
log_print(report)

# Per-class metrics
precision, recall, f1, support = precision_recall_fscore_support(all_labels, all_predictions, average=None)
log_print("Per-class metrics:")
for i, class_name in enumerate(class_names):
    log_print(f"{class_name}: Precision={precision[i]:.4f}, Recall={recall[i]:.4f}, F1={f1[i]:.4f}, Support={support[i]}")

# Overall metrics
precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(all_labels, all_predictions, average='macro')
precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(all_labels, all_predictions, average='weighted')

log_print(f"Macro averages: Precision={precision_macro:.4f}, Recall={recall_macro:.4f}, F1={f1_macro:.4f}")
log_print(f"Weighted averages: Precision={precision_weighted:.4f}, Recall={recall_weighted:.4f}, F1={f1_weighted:.4f}")
