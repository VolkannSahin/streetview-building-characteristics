# Complete Model Training Guide - Building AI from Street View Images

This comprehensive guide covers everything you need to train machine learning models to analyze building characteristics from street view images. It includes essential configurations, optimization techniques, and best practices for reliable, production-ready results.

## 🎯 What These Models Can Do

### 1. Building Type Classification
Predicts building types from street view images with high accuracy.

**Building Categories:**
- **EFH** - Single Family House (Einfamilienhaus)
- **DHH** - Multi-Family House (Doppelhaushälfte) 
- **RH** - Row House (Reihenhaus)
- **Office** - Commercial/Office Buildings
- **ZFH** - Two-Family House (Zweifamilienhaus)

**Dataset Note:** ZFH and DHH are architecturally similar, so we merged ZFH→DHH for better classification accuracy. All specialized datasets use `(ZFH_to_DHH_*)` naming convention.

**Three Classification Subtasks:**
1. **4-Class Full Classification**: EFH, DHH, RH, Office (complete building type recognition)
2. **3-Class Residential**: EFH, DHH, RH (residential buildings only, higher accuracy)
3. **Binary Classification**: Residential vs Office (simple commercial detection)

**Location**: `training_scripts_btype/`

### 2. Floor Count Prediction
- Classifies the number of floors in a building
- **Location**: `training_scripts_floor/`

### 3. Construction Year Estimation
- Predicts when a building was constructed (regression task)
- **Location**: `training_scripts_year/`

### 4. Window-to-Wall Ratio Analysis
- Uses SegFormer semantic segmentation to identify facade and window pixels
- Calculates precise WWR = Window Area / Facade Area
- Validates against expected ratios by construction year and building type
- **Location**: `training_scripts_wwr/`
- **Key Scripts**: `training_window_to_wall_segmentation.py`,`single_image_segmentation.py`

## 📊 Choosing the Right Dataset

**📁 Dataset Location**: `../pured-excels/` folder

Use the **specialized dataset** that matches your task for optimal results:

| Task | Recommended Dataset | Classes | Why Use This |
|------|-------------------|---------|--------------|
| **🏠 Building Types (3-class)** | `(ZFH_to_DHH_no_office)pured-buildings...xlsx` | EFH, DHH, RH | Residential-focused, cleaner classification. |
| **🏠 Building Types (4-class)** | `(ZFH_to_DHH)pured-buildings...xlsx` | EFH, DHH, RH, Office | Full building type range including offices. |
| **📊 Floor Prediction** | `(floors-special)pured-buildings...xlsx` | 1, 2, 3, 4, 5+ floors | Optimized floor count data with additional dataset specific to floor task. You need to add the additional UK dataset to your actual image folder with specific names, edit the .xlsx file if necessary. |
| **🪟 Window-Wall Ratio** | `window-to-wall-validation-ratios...xlsx` | WWR by construction year | Specialized for window validation. |
| **🔬 General/Testing** | `pured-buildings_data_valid...xlsx` | All data with image validity flags | Complete filtered dataset. |


## 🤖 Available Models

### Standard Neural Network Models
| Model | File |
|-------|------|
| **DINOv2 ViT** | `DINOV2.py` |
| **Google ViT** | `google_vit.py` |
| **VGG16 Classifier** | `vgg16_classify.py` |
| **VGG16 Regressor** | `vgg16_regressor.py` |
| **ResNet50** | `resnet50_classifier.py` |
| **EfficientNet** | `efnetv2s_regressor.py` |
| **ResNet34** | `resnet34_regressor.py` |
| **Xception** | `xception.py` |

### Specialized Task Models
| Task | Model Type | File | Description |
|------|------------|------|-------------|
| **Year Prediction** | DINOv2 + SVR Hybrid | `training_years_svr_with_DINOv2_base.py` | Feature extraction + regression combination |
| **WWR Analysis** | SegFormer Segmentation | `training_window_to_wall_segmentation.py` | Semantic segmentation for facade/window detection |
| **Single Image WWR** | SegFormer Demo | `single_image_segmentation.py` | Interactive WWR analysis for individual images |

## Installation & Dependencies

### Install Required Packages
All project dependencies are listed in `requirements.txt`. Install them using:

```bash
# Install all required packages
pip install -r requirements.txt

# Or for conda users (some packages might need pip)
conda install --file requirements.txt
```

**Key Dependencies Included:**
- **Deep Learning**: PyTorch, torchvision, transformers (for ViT, DINOv2, SegFormer)
- **Traditional ML**: scikit-learn, joblib (for SVR models)
- **Computer Vision**: OpenCV, Pillow (image processing)
- **Data Processing**: pandas, numpy, openpyxl (Excel files)
- **Visualization**: matplotlib, seaborn (plotting)
- **Model Utilities**: timm (Xception), torchmetrics (evaluation)
- **Legacy Support**: TensorFlow/Keras (Places365 VGG16 models)

**Hardware Support:**
- Apple Silicon (M1/M2/M3) with MPS acceleration
- NVIDIA GPUs with CUDA support
- CPU fallback for systems without dedicated GPUs

## 🚀 Quick Start Guide

### Step 1: Choose Your Task and Script

**For Building Type Classification:**
```bash
# Example starter script
cd training_scripts_btype/
python training_btype_all_classifier_cnn.py
```

**For Floor Prediction:**
```bash
# Example starter script  
cd training_scripts_floor/
python training_floors_classifier_cnn.py
```

**For Window-to-Wall Ratio Analysis:**
```bash
# Single image analysis
cd training_scripts_wwr/
python single_image_segmentation.py

# Batch validation against expected ratios
python training_window_to_wall_segmentation.py
```

**For Construction Year Estimation (Hybrid Approach):**
```bash
# DINOv2 + SVR hybrid model
cd training_scripts_year/
python training_years_svr_with_DINOv2_base.py
```

### Step 2: Update File Paths (CRITICAL - Must Do This!)

**⚠️ IMPORTANT: You MUST change these paths in your chosen script or it will fail:**

```python
# 1. Change this Excel file path to your data:
df = pd.read_excel("YOUR_EXCEL_FILE.xlsx")

# 2. Change this image folder path (CRITICAL!):
image_folder = "/path/to/your/images/"
```

**🚨 Common Error:** If you don't update the `image_folder` path, you'll get "FileNotFoundError" when the script tries to load images.

**Example - What to Change:**
```python
# BEFORE (default paths in script - WILL NOT WORK for you):
df = pd.read_excel("pured-buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx")
image_folder = "/Users/volkansahin/Desktop/idp-code/data/street_view_images_valid_pitch10_outdoor_addressfirst_v2/"

# AFTER (your paths - UPDATE THESE!):
df = pd.read_excel("../pured-excels/(ZFH_to_DHH_no_office)pured-buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx")
image_folder = "/your/actual/path/to/street_view_images/"
```

**Dataset Examples for Different Tasks:**
```python
# Building Type Classification (3 classes)
df = pd.read_excel("../pured-excels/(ZFH_to_DHH_no_office)pured-buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx")

# Building Type Classification (4 classes including office)
df = pd.read_excel("../pured-excels/(ZFH_to_DHH)pured-buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx")

# Floor Prediction (specialized dataset)
df = pd.read_excel("../pured-excels/(floors-special)pured-buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx")

# General experimentation
df = pd.read_excel("../pured-excels/pured-buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx")
```

### Step 3: Select Your Model

Find this section in the script and uncomment your preferred model or import a new model from `models/` with corresponding parameters:

```python
# Choose ONE of these models:
model = ResNet50_Classifier(num_classes=3).to(device)        # Fast, good accuracy
# model = DINOv2_Classifier(num_classes=3).to(device)       # Slower, best accuracy
# model = ViT_Regression().to(device)                       # Medium speed, very good
```

### Step 4: Configure Training Settings

#### Model Architecture Variants
Each model in the `/models/` folder includes multiple architecture variants that are commented out. You can switch between different configurations to optimize performance for your specific task.

**🔧 Available Architecture Variants:**
- **Standard Version**: Frozen backbone, basic classifier head
- **Unfrozen Version**: Allows fine-tuning of pre-trained layers for better accuracy
- **Extended Layers**: Additional linear layers for complex feature learning
- **Dropout Variants**: Different dropout rates for regularization
- **Custom Heads**: Task-specific output layers for regression vs classification

**💡 How to Switch Variants:**
1. **Comment out** the current model line (add `#` at the beginning)
2. **Uncomment** your desired variant (remove `#` from the line)
3. **Adjust parameters** like `num_classes` to match your task

```python
# Example from google_vit.py model file:

# To use Cmplx_v1 (unfreeze last 2 layers):
# Find this block in the model file and uncomment it:
"""# Cmplx_v1
for param in self.vit.encoder.layer[-2:].parameters():  # Unfreeze last 2 layers
    param.requires_grad = True"""

# To use Cmplx_v2 (unfreeze last 3 layers):
# Find this block and uncomment it instead:
"""# Cmplx_v2
for param in self.vit.encoder.layer[-3:].parameters():  # Unfreeze last 3 layers
    param.requires_grad = True"""

# Different regressor head options (choose one by uncommenting):
# Simple regressor:
"""self.regressor = nn.Sequential(
    nn.Linear(768, 256),
    nn.ReLU(),
    nn.Linear(256, num_classes)
)"""

# Complex regressor with BatchNorm and Dropout:
"""self.regressor = nn.Sequential(
    nn.Linear(768, 1024),
    nn.BatchNorm1d(1024),
    nn.SiLU(),
    nn.Dropout(0.4),
    # ... more layers
)"""
```

#### Basic Settings
```python
epochs = 100        # Maximum number of training rounds
patience = 10       # Stop early if no improvement for 10 rounds
best_model_filename = "best_model_name.pth"  # Model save filename (customize this!)
```


#### Model Weights & Log Filename Best Practices

**💡 IMPORTANT: Customize both model and log filenames!** Find these lines in your script and change them:

```python
# BEFORE (generic names - change these!):
best_model_filename = "best_model_name.pth"
logging.basicConfig(filename="training_log.txt", ...)

# AFTER (descriptive names - use patterns like these):
best_model_filename = "best_resnet50_buildings_adamw_v1_b32_lr0001.pth"
logging.basicConfig(filename="resnet50_buildings_adamw_v1_b32_lr0001.txt", ...)
```

**Recommended naming pattern (for both model weights and logs):**
- Include architecture: `resnet50`, `vgg16`, `dinov2`
- Include task: `buildings`, `floors`, `years`
- Include key parameters: `epoch100`, `lr0001`, `batch32`, `adamw` or `sgd`
- Use suffixes to indicate which variant of the model you use: `_v1`, `_v2`, `_UnfreezedLayer1` ...
- Keep model `.pth` and log `.txt` extensions

#### Batch Size
```python
batch_size=32       # How many images to process at once
```

- **Smaller (8-16)**: Uses less memory, more stable training
- **Larger (64-128)**: Faster training, needs more GPU memory

#### Learning Rate and Optimizer
```python
# Choose your optimizer:
optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-3)    # Recommended
# optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)    # Alternative
# optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)           # Classic
```

**Learning Rate Guide:**
- **Higher (0.001-0.01)**: Faster learning, might be unstable
- **Lower (0.0001-0.0005)**: Slower but more stable learning
- **Very Low (0.00001)**: Very careful learning, might be too slow

#### Learning Rate Scheduler
```python
# Choose your scheduler (essential for good training):
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)    # Recommended
# scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)    # Adaptive
# scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)    # Simple step decay
```

**Scheduler Guide:**
- **CosineAnnealingLR**: Smooth learning rate decay, good for most tasks
- **ReduceLROnPlateau**: Reduces LR when validation loss stops improving
- **StepLR**: Reduces LR at fixed intervals

#### Loss Functions
```python
# For Classification (predicting categories):
criterion = nn.CrossEntropyLoss()

# For Regression (predicting numbers):
# criterion = nn.L1Loss()        # Mean Absolute Error
# criterion = nn.MSELoss()       # Mean Squared Error
```

### Step 5: Configure Data Augmentation (Essential for Good Results)

**You MUST choose the right augmentation strategy** based on your data:

Find this commented section and remove the `"""` to enable stronger augmentation:

```python
"""# Stronger Augmentation - REMOVE THESE QUOTES TO ENABLE
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomAffine(degrees=45, translate=(0.3, 0.3), ...),
    # ... more augmentations
])"""
```



### Step 6: Run the Script

```bash
python training_btype_all_classifier_cnn.py
```

## 📊 Understanding Training Output

### During Training
```
Epoch [1/100], Training Loss: 1.2345, Training Accuracy: 45.67%, Validation Loss: 1.1234, Validation Accuracy: 48.23%
```

**What These Numbers Mean:**
- **Training Loss/Accuracy**: How well the model performs on training data
- **Validation Loss/Accuracy**: How well it performs on unseen data (more important!)
- **Good signs**: Both losses decreasing, validation accuracy increasing
- **Warning signs**: Training accuracy much higher than validation (overfitting)

### Files Created
- **`best_model_filename.pth`**: Your trained model (filename defined in script variable - keep this!)
- **`training_log.txt`**: Detailed training progress (filename also defined in script variable)
- **`confusion_matrix.png`**: Visual showing model performance (created only for few models)
- **`val_confusion_matrix_epoch_X.png`**: Validation performance over time (created only for few models)

## 🔧 Troubleshooting Common Issues

### Performance Issues
**Training is too slow:**
- Use a smaller model version (A version with a low number of layers)
- Increase batch_size if you have memory
- Enable simpler augmentation

**Poor accuracy:**
- Experiment with hyperparemeters (learning rate, patience, batch size ...)
- Enabling stronger augmentation may work (But also could lead to no learning at all due to increasing complexity)
- Try a different model (DINOv2 for best accuracy most of the time)
- Try different optimizer: switch from AdamW to Adam
- Check if your data paths are correct

### File Errors
**File not found errors:**
- Double-check your Excel file path
- Make sure image folder path is correct
- Verify image files exist in the specified folder

## 🔧 Model Configurations

### Model Flexibility (Important for Different Tasks)
The models are designed to be highly flexible. You MUST adapt them for different tasks by changing the output layer configuration:

```python
# For classification (building types, floors as categories)
num_classes = 5  # For 5 building types
model = VGG16Model(num_classes=num_classes)  # Classification mode

# For regression (construction year, floors as continuous)
num_classes = 1  # Single continuous output
model = VGG16Model(num_classes=num_classes)  # Regression mode
```

### Essential Data Augmentation Configuration

**Standard Augmentation (Default):**
```python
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
    transforms.ToTensor(), # COMMENT OUT THIS LINE IF YOU ARE USING GOOGLE ViT MODEL
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # COMMENT OUT THIS LINE IF YOU ARE USING GOOGLE ViT MODEL
])
```

**Aggressive Augmentation (For Limited/Challenging Data and Experimentation):**
```python
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomAffine(
        degrees=45,  # Allow up to ±45° rotation
        translate=(0.3, 0.3),  # Allow up to 30% translation
        shear=0.2,  # Stronger shear
        scale=(0.7, 1.3)  # More aggressive zooming
    ),
    transforms.RandomHorizontalFlip(p=0.7),  # 70% chance to flip horizontally
    transforms.RandomVerticalFlip(p=0.3),  # 30% chance to flip vertically
    transforms.ColorJitter(
        brightness=(0.5, 1.5),  # More variation in brightness
        contrast=(0.5, 1.5),  # More variation in contrast
        saturation=(0.5, 1.5),  # Higher saturation variation
        hue=0.2  # Stronger hue shifts
    ),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.0))], p=0.3),
    transforms.RandomGrayscale(p=0.2),
    transforms.ToTensor(), # COMMENT OUT THIS LINE IF YOU ARE USING GOOGLE ViT MODEL
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # COMMENT OUT THIS LINE IF YOU ARE USING GOOGLE ViT MODEL
])
```

### Device Configuration (GPU vs CPU)

**Simple Device Setup:**
- **Apple Silicon (M1/M2/M3)**: Use `mps` for faster training
- **NVIDIA GPUs**: Use `cuda` for faster training  
- **No GPU**: Falls back to `cpu` (slower but works)

**Find this line in your script and update if needed:**
```python
# Most scripts already have this - just verify it's there:
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Or for NVIDIA GPUs add this and comment out the above line:
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

### Learning Rate Scheduler Setup

**Important scheduler options you should configure:**
```python
# Step scheduler (default in most scripts)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

# Plateau-based scheduler (recommended for adaptive learning)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5, 
    verbose=True, min_lr=1e-6
)

# Cosine annealing (smooth decay)
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=epochs, eta_min=1e-6
)
```

### Parameter Optimization
Manually experiment with different parameters in the training scripts to find the best:
- Learning rate
- Weight decay  
- Dropout rate
- Batch size

### Multiple Model Comparison
Train several models with the same data and compare results in the log files.

### Custom Model Architecture
Modify files in `models/` folder to create your own neural network designs.

## 🏗️ Hybrid Year Prediction: DINOv2 + SVR

For construction year estimation, we use a hybrid approach combining deep learning feature extraction with traditional machine learning regression.

### 🤖 Architecture Overview
**Stage 1**: DINOv2-base extracts rich visual features from building images
**Stage 2**: Support Vector Regression (SVR) maps features to construction years

**Why This Hybrid Approach?**
- **DINOv2**: Excellent at capturing architectural details and visual patterns
- **SVR**: Robust regression for mapping complex features to continuous years
- **Combination**: More stable and interpretable than end-to-end deep learning

### 🚀 Quick Start: Hybrid Year Prediction

#### Step 1: Training Script Location
**File**: `training_scripts_year/training_years_svr_with_DINOv2_base.py`

#### Step 2: Update Dataset Paths
**⚠️ CRITICAL: Update these paths in the script:**
```python
# Dataset Excel file
df = pd.read_excel("pured-buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx")

# Image folder path
image_folder = "/path/to/your/street_view_images/"
```

#### Step 3: Run Training
```bash
cd training_scripts_year/
python training_years_svr_with_DINOv2_base.py
```

### 🔧 Hybrid Model Configuration

#### DINOv2 Feature Extraction
```python
# Load pre-trained DINOv2-base model
dinov2 = AutoModel.from_pretrained("facebook/dinov2-base").to(device)
dinov2.eval()  # Freeze for feature extraction only

# Extract CLS token embeddings (768-dimensional global image representation)
outputs = dinov2(images)
features = outputs["last_hidden_state"][:, 0, :]  # CLS Token
```

#### SVR Hyperparameter Optimization
```python
# Automatic hyperparameter search with validation monitoring
for C in [0.1, 1, 10, 100, 1000, 10000, 100000]:
    svr = SVR(C=C, kernel="rbf", gamma="scale")
    svr.fit(X_train_scaled, y_train)
    
    # Validation-based model selection
    val_mae = mean_absolute_error(y_val, y_val_pred)
```

#### Feature Normalization
```python
# StandardScaler for feature normalization (essential for SVR)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
```

### 📊 Training Process & Results

#### Dataset Splits
- **Training**: 80% (feature extraction + SVR training)
- **Validation**: 10% (hyperparameter selection)
- **Test**: 10% (final evaluation)

#### Feature Extraction Phase
```
Loading DINOv2 model...
Training samples: 3,841
Validation samples: 480
Test samples: 481
Extracting features... (768 dimensions per image)
```

#### SVR Training Phase with Hyperparameter Search
```
SVR with C=0.1, Validation MAE: 15.32 years
SVR with C=1, Validation MAE: 12.87 years
SVR with C=10, Validation MAE: 11.45 years
SVR with C=100, Validation MAE: 10.92 years
SVR with C=1000, Validation MAE: 11.23 years
Best Model Selected (C=100) with Validation MAE: 10.92 years
```

#### Final Example Results
```
Final Test MAE: 11.15 years
```

### 🔧 Advanced Configuration Options

#### Device Selection
```python
# Automatic device selection
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# For NVIDIA GPUs:
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

#### Alternative SVR Configurations
```python
# Linear SVR (faster, simpler)
svr = SVR(kernel="linear", C=1.0)

# Polynomial SVR (captures complex patterns)
svr = SVR(kernel="poly", degree=3, C=100)

# Custom RBF parameters
svr = SVR(kernel="rbf", C=100, gamma=0.001, epsilon=0.1)
```

#### Early Stopping
```python
# Built-in early stopping based on validation performance
early_stop_patience = 10
# Training stops if no improvement for 10 consecutive C values
```

### 📁 Generated Files
After training completion:
- **`best_svr_with_dinov2_vitb14_model.pkl`**: Trained SVR model
- **`scaler_svr_with_dinov2_vitb14.pkl`**: Feature scaler for inference
- **`svr_with_dinov2_vitb14.txt`**: Detailed training log

### 🔄 Using Trained Models for Inference
```python
# Load trained model and scaler
svr_model = joblib.load("best_svr_with_dinov2_vitb14_model.pkl")
scaler = joblib.load("scaler_svr_with_dinov2_vitb14.pkl")

# Extract features from new image using DINOv2
features = extract_dinov2_features(new_image)
features_scaled = scaler.transform(features.reshape(1, -1))

# Predict construction year
predicted_year = svr_model.predict(features_scaled)[0]
```


## 🪟 Window-to-Wall Ratio (WWR) Analysis with SegFormer

The WWR task uses semantic segmentation to identify and measure window and facade areas in building images, providing precise architectural analysis.

### 🎯 What is WWR Analysis?
Window-to-Wall Ratio (WWR) is calculated as:
```
WWR = Window Area / Facade Area
```

### 🤖 SegFormer Model Architecture
We use a pre-trained SegFormer model specifically fine-tuned for facade segmentation:

**Model**: `Xpitfire/segformer-finetuned-segments-cmp-facade`
**Classes Detected**: 13 building elements including facade, window, door, balcony, etc.
**Key Classes for WWR**: Facade (class 2) and Window (class 3)

### 🚀 Quick Start: WWR Analysis

#### WWR Validation
**Location**: `training_scripts_wwr/training_window_to_wall_segmentation.py`

**⚠️ Update these paths in the script:**
```python
# Excel file with building data
df = pd.read_excel("(ZFH_to_DHH)pured-buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx")

# Expected WWR validation data by construction year and building type
expected_df = pd.read_excel("window-to-wall-validation-ratios-categ-by-constr-year.xlsx")

# Image folder path
image_path = "/path/to/street_view_images/"
```

**Run the validation:**
```bash
python training_window_to_wall_segmentation.py
```
**What script does:**
- Segments the image into 13 architectural elements
- Counts facade and window pixels
- Calculates WWR ratio
- Validates the results and calculates the error

### 📊 Understanding WWR Results

#### Single Image Output Example:
```
Processing image: image_55.jpg
Image dimensions: 640 x 640
facade: 89,432 pixels
window: 24,156 pixels
Window-to-Wall Ratio (WWR): 0.2701
Facade coverage: 21.85% of image
Window coverage: 5.90% of image
```

#### Batch Validation Metrics:
- **MAE (Mean Absolute Error)**: Average difference between predicted and expected WWR
- **MAPE (Mean Absolute Percentage Error)**: Percentage-based error metric
- **RMSE (Root Mean Squared Error)**: Penalty for large prediction errors
- **Building Type Analysis**: Performance breakdown by EFH, DHH, RH building types
- **Year Interval Analysis**: Performance across different construction periods

## 📈 Visualization Scripts

The `plotting_scripts/` folder contains example scripts that parse training log files and create plots to visualize model performance.

**Available Scripts:**
- `plot_btype_floor.py` - Plots training/validation curves for classification tasks
- `plot_year.py` - Plots loss curves for year regression models  
- `plot_year_svr.py` - Plots SVR hyperparameter tuning results
- `plot_wwr_building_type.py` - Plots WWR accuracy by building type
- `plot_wwr_year_interval.py` - Plots WWR accuracy by construction period

**Usage:** Update the log file path in each script, then run:
```bash
cd plotting_scripts/
python plot_[script_name].py
```

## 🔮 Using Trained Models for Inference

**Simple Example - Load model and predict:**
```python
import torch
from PIL import Image
from models.DINOV2 import DINOv2

# Load trained model
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = DINOv2(num_classes=1).to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()

# Predict on new image
def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    # Apply same transforms used in training
    image = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        prediction = model(image).item()
    return prediction

# Example usage
result = predict("building_image.jpg")
print(f"Prediction: {result}")
```



## Best Performing Models & Results

This section documents the top-performing models for each task, including their configurations and training logs. **Models marked with ⭐ achieved the best results and are featured in our research paper.**

### 🏠 Building Type Classification

#### 5-Class Full Classification (EFH, DHH, RH, Office, ZFH)
| Model | Log File | Key Parameters | Status |
|-------|----------|----------------|---------|
| **DINOv2** ⭐ | `train-logs/train-logs-btypes/dinov2_btypes_sgd_b32_V2_NoUnf_drp04.txt` | SGD, batch=32, V2 architecture, no unfreezing, dropout=0.4 | **Paper Model** |
| **Google ViT** ⭐ | `train-logs/train-logs-btypes/google_vit_base_patch16_224_in21k_btypes_adamW_cmplxV5_b64_Unf3_StrongerAug.txt` | AdamW, complex V5, batch=64, unfreeze last 3 layers, strong augmentation | **Paper Model** |
| **ResNet50** ⭐ | `train-logs/train-logs-btypes/resnet50_btypes_CEL_adamw_v3_b32.txt` | Cross-entropy loss, AdamW, V3 architecture, batch=32 | **Paper Model** |
| **VGG16** ⭐ | `train-logs/train-logs-btypes/vgg16_btypes_adamw_v8_paper_b32.txt` | AdamW, V8 configuration, batch=32 | **Paper Model** |

#### 4-Class Reduced Classification (EFH, DHH, RH, Office - without ZFH)
| Model | Log File | Key Parameters | Status |
|-------|----------|----------------|---------|
| **DINOv2** ⭐ | `train-logs/train-logs-btypes-ReducedClass/dinov2_btypes_ReducedClasses_adamW_b128_V2_lr0.0001_NoUnf.txt` | AdamW, batch=128, V2 arch, lr=0.0001, no unfreezing | **Paper Model** |

#### 3-Class Residential Classification (EFH, DHH, RH - without Office)
| Model | Log File | Key Parameters | Status |
|-------|----------|----------------|---------|
| **DINOv2** ⭐ | `train-logs/train-logs-btypes-NoOffice3Classes/dinov2_btype_NoOffice_b64_V2_lr0.0001_NoUnf` | AdamW, batch=64, V2 arch, lr=0.0001, no unfreezing | **Paper Model** |

#### 2-Class Binary Classification (Residential vs Office)
| Model | Log File | Key Parameters | Status |
|-------|----------|----------------|---------|
| **DINOv2** ⭐ | `train-logs/train-logs-btypes-ResOrOffice/dinov2_btype_ReducedClasses_Res_Office_Weighted_Loss_wConfMat_and_Batches_adamW_b64_V2_lr0.0001_NoUnf` | AdamW, batch=64, V2 arch, lr=0.0001, weighted loss, no unfreezing | **Paper Model** |

### 📊 Floor Count Prediction

| Model | Log File | Key Parameters | Status |
|-------|----------|----------------|---------|
| **DINOv2** ⭐ | `train-logs/train-logs-floors/dinov2_floors_adamW_b64_V2_lr0.0005_NoUnf.txt` | AdamW, batch=64, V2 architecture, lr=0.0005, no unfreezing | **Paper Model** |
| **Google ViT** ⭐ | `train-logs/train-logs-floors/google_vit_floors_adamW_b64_V2_lr0.0001_NoUnf_StrongAug.txt` | AdamW, batch=64, V2, lr=0.0001, no unfreezing of inner layers, strong augmentation | **Paper Model** |

### 🏗️ Construction Year Estimation

#### CNN/ViT Approaches
| Model | Log File | Key Parameters | Status |
|-------|----------|----------------|---------|
| **Google ViT** ⭐ | `train-logs/train-logs-years/google_vit_base_patch16_224_in21k_year_maeSmooth_adamW_cmplx_b64.txt` | MAE + smooth loss, AdamW, complex architecture, batch=64 | **Paper Model** |
| **VGG16** ⭐ | `train-logs/train-logs-years/VGG16_maeSmooth_adamW_b32_v2.txt` | MAE + smooth loss, AdamW, batch=32, V2 configuration | **Paper Model** |

#### Hybrid Approach (Best Overall Performance in Years Task)
| Method | Log File | Key Parameters | Status |
|--------|----------|----------------|---------|
| **DINOv2 + SVR** ⭐ | `SVR-Hybrid-logs-weights/SVR-DINOv2B/TRAINING-svr_with_dinov2_vitb14.txt` | DINOv2-base feature extraction + Support Vector Regression | **Paper Model** |

### 🪟 Window-to-Wall Ratio Analysis

| Method | Log File | Description | Status |
|--------|----------|-------------|---------|
| **SegFormer** | `wwr-SegFormer-validation-logs/segformer_window_wall_ratio_eval_score_year_+_year_interval_just_types.txt` | Building type specific analysis | Best Performance |
| **SegFormer** | `wwr-SegFormer-validation-logs/segformer_window_wall_ratio_eval_score_year_+_year_interval.txt` | Year interval analysis | Comprehensive Results |
| **SegFormer** | `wwr-SegFormer-validation-logs/segformer_window_wall_ratio_eval_score.txt` | Overall WWR evaluation | General Performance |

### 📋 Understanding Log File Naming Convention

**Common Parameters in Filenames:**
- **Model Architecture**: `dinov2`, `google_vit`, `resnet50`, `vgg16`
- **Optimizer**: `adamW`, `sgd`, `adam`
- **Batch Size**: `b32`, `b64`, `b128` (batch size 32, 64, 128)
- **Learning Rate**: `lr0.0001`, `lr0.0005` (learning rate values)
- **Architecture Variants**: `V2`, `V3`, `V5`, `cmplx`, `cmplxV5`
- **Unfreezing**: `NoUnf` (no unfreezing), `Unf3` (unfreeze last 3 layers)
- **Augmentation**: `StrongerAug`, `StrongAug` (enhanced data augmentation)
- **Loss Functions**: `CEL` (Cross-Entropy Loss), `maeSmooth` (MAE with smoothing)
- **Regularization**: `drp04` (dropout 0.4)

### 📖 Accessing Detailed Results

**🚨 IMPORTANT: Check the Log Files for Exact Configurations!**

The table above provides general parameter information extracted from filenames, but **you MUST check the actual log files** to get the complete and exact configurations used for training.

**Log File Locations:**
- **Building Types**: `train-logs/train-logs-btypes/`
- **Reduced Classes**: `train-logs/train-logs-btypes-ReducedClass/`
- **Floor Prediction**: `train-logs/train-logs-floors/`
- **Year Estimation**: `train-logs/train-logs-years/`
- **SVR Hybrid**: `SVR-Hybrid-logs-weights/`
- **WWR Analysis**: `wwr-SegFormer-validation-logs/`

**Each log file contains the configurations - CHECK THESE FOR COMPLETE DETAILS:**
- **Hyperparameter configurations** (learning rates, schedulers, optimizers)
- **Model architecture variants and unfreezing strategies**
- **Data augmentation settings**
- **Epoch-by-epoch training progress**
- **Validation metrics and early stopping criteria**
- **Final model performance statistics**

**Paper Models**: Log files marked with ****...** contains the best results and the configurations for the specific tasks. They were also used in the report.

## 🆘 Getting Help

If you encounter issues:
1. Check the `.txt` log files for error messages
2. Verify all file paths are correct
3. Try with a smaller dataset first (10-100 images)

## 🔗 Related Documentation

📚 **See Also:**
- `README_GoogleStreetView.md` - Collecting building images with Google Street View API

---