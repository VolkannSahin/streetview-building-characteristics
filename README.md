# Building Analysis AI Models - Code Documentation

This folder contains machine learning models and training scripts for analyzing building characteristics from street view images. The system can predict building types, number of floors, construction years, and window-to-wall ratios.

## 📚 Documentation Structure

This project provides two comprehensive guides covering the complete workflow:

### 📖 **Choose Your Guide:**

1. **🗺️ [Data Collection Guide](README_GoogleStreetView.md)**
   - **Start Here!** Collect building images using Google Street View API
   - Setup API keys, configure parameters, download street view images

2. **🤖 [Complete Training Guide](README_ModelTraining.md)**  
   - Train AI models with all essential configurations for production-ready results
   - Quick start, model selection, essential optimizations, troubleshooting, best practices


---

## 🚀 Quick Start Path

**New to this project? Follow this path:**

1. **📥 Data Collection** → `README_GoogleStreetView.md`
   - Set up Google Street View API
   - Download building images from addresses/coordinates

2. **🎯 Complete Model Training** → `README_ModelTraining.md`  
   - Choose your task and train models with essential configurations
   - Includes all optimization, monitoring, and production-ready setup

---

## 📁 Project Structure

```
idp-code/
├── code/                           # Training scripts and models
│   ├── models/                     # Neural network architectures
│   ├── training_scripts_*/         # Training scripts by task
│   ├── inference_scripts/          # Prediction scripts
│   ├── gsv_image_fetching.../      # Google Street View data collection
│   └── image_purification.py      # Image quality filtering
├── data/                          # Raw images and metadata
│   └── street_view_images_*/       # Downloaded street view images
├── pured-excels/                  # 📊 Specialized datasets (filtered)
│   ├── pured-buildings_data_valid...xlsx           # Main dataset with validation
│   ├── (floors-special)pured-buildings...xlsx      # Floor prediction dataset
│   ├── (ZFH_to_DHH_no_office)pured-buildings...xlsx # 3-class building types
│   ├── (ZFH_to_DHH)pured-buildings...xlsx          # 4-class building types
│   └── window-to-wall-validation-ratios...xlsx     # WWR validation data
├── train-logs/                    # Training logs and results
├── train-weights/                 # Saved model weights
└── plots/                         # Training visualizations
```

**💡 Key Folders:**
- **`pured-excels/`** - Start here for datasets (pre-filtered and task-optimized)
- **`code/`** - All training and collection scripts
- **`data/`** - Raw street view images and metadata

## 🎯 What These Models Can Do

### **AI Capabilities:**
- **🏠 Building Type Classification**: EFH, DHH, RH identification  
- **📊 Floor Count Prediction**: Estimate number of floors
- **📅 Construction Year**: Predict building age
- **🪟 Window-to-Wall Ratio**: Calculate window coverage

### **Available Architectures:**
- **ResNet50/34**
- **DINOv2**  
- **Google Vision Transformer**
- **VGG16**
- **EfficientNet**
- **Xception**

📖 **Detailed model information**: See `README_ModelTraining.md`

## 🚀 Get Started

### **Step-by-Step Process:**

1. **📥 Collect Data** → `README_GoogleStreetView.md`
   ```bash
   cd gsv_image_fetching_script_and_excel_data/
   python gsv_data_fetching_script.py
   ```

2. **🤖 Train Models** → `README_ModelTraining.md`
   ```bash
   cd training_scripts_btype/
   python training_btype_all_classifier_cnn.py
   ```

3. **⚡ Deploy and Use Models** → See training guide for inference setup
   - Use trained models for predictions
   - Production deployment configurations


## 🆘 Need Help?

- **🆘 Troubleshooting**: Check individual guide troubleshooting sections
- **📖 Detailed Instructions**: See specialized README files
- **⚙️ Complete Training Guide**: `README_ModelTraining.md` includes all essential configurations

---