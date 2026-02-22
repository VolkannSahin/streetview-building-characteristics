# Google Street View Data Fetching - Building Images Collection

This guide covers how to automatically download street view images of buildings using Google Street View API for machine learning model training.

## 📍 Location

**Script:** `gsv_image_fetching_script_and_excel_data/gsv_data_fetching_script.py`

## 🎯 What It Does

- Takes an Excel file with building addresses or coordinates
- Downloads street view images for each building
- Creates metadata files with image information
- Produces a new Excel file with image filenames and metadata

## 🔑 Setup Requirements

### 1. Get Google Street View API Key

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Enable Street View Static API
3. Create an API key
4. Replace `API_KEY = "..."` in the script with your key

### 2. Set up Billing

⚠️ **Important**: This API costs money per request. Set up billing in Google Cloud Console and monitor usage carefully.

## 📊 Input Excel File Format

Your Excel file should have these columns:

| Column | Description | Example |
|--------|-------------|---------|
| `Adresse` | Street address | "Dr-Karl-Lexer-Weg 300, Munich" |
| `lat` | Latitude coordinate (backup) | 48.1351 |
| `long` | Longitude coordinate (backup) | 11.5820 |

**Example Excel structure:**
```
Adresse                          lat        long
"Dr-Karl-Lexer-Weg 300, Munich"  48.1351   11.5820
"Hauptstraße 15, Berlin"         52.5200   13.4050
```

## ⚙️ Script Configuration

### API Settings
```python
# API Configuration
API_KEY = "YOUR_API_KEY_HERE"  # ← Change this!

# Image Settings
"size": "640x640"      # Image resolution (can change to 512x512, 1024x1024)
"pitch": "10"          # Camera angle (0-90 degrees, 10 is slightly upward)
"source": "outdoor"    # Only outdoor images (no indoor Street View)
```

### File Paths
```python
# File Paths - UPDATE THESE:
input_xlsx = "../data/buildings_data/your_building_data.xlsx"
output_images_dir = "../data/street_view_images/"
output_xlsx_file = "../data/buildings_data/processed_building_data.xlsx"
```

## 🏃‍♂️ How to Run

### Step 1: Update Script Paths
```python
input_xlsx = "path/to/your/building_data.xlsx"
output_images_dir = "path/where/images/will/be/saved/"
output_xlsx_file = "path/to/output/processed_data.xlsx"
```

### Step 2: Add Your API Key
```python
API_KEY = "your_actual_api_key_here"
```

### Step 3: Run the Script
```bash
cd gsv_image_fetching_script_and_excel_data/
python gsv_data_fetching_script.py
```

## 📁 Output Files

### Images Folder Structure
```
street_view_images/
├── image_1.jpg         # Building 1 street view
├── image_2.jpg         # Building 2 street view
├── image_3.jpg         # Building 3 street view
└── metadata/
    ├── metadata_1.json # Image 1 GPS and date info
    ├── metadata_2.json # Image 2 GPS and date info
    └── metadata_3.json # Image 3 GPS and date info
```

### Updated Excel File
Your original data **plus** these new columns:
- **`Image_File`**: Filename of downloaded image (e.g., "image_1.jpg")
- **`Metadata_Status`**: "OK" if image found, "ZERO_RESULTS" if not
- **`Metadata_Latitude`**: Actual GPS location of the image
- **`Metadata_Longitude`**: Actual GPS location of the image
- **`Metadata_PanoID`**: Google's unique image identifier
- **`Metadata_Date`**: When the street view image was taken
- **`Metadata_File`**: Metadata filename

### 📊 Available Specialized Datasets

After data collection and purification, you'll have access to specialized datasets optimized for different tasks:

**📁 Location**: `../pured-excels/` folder

| Dataset | Purpose | Classes/Target | Use Case |
|---------|---------|----------------|----------|
| **`pured-buildings_data_valid...xlsx`** | **Main Dataset** | All building data with `valid_image` column | Complete dataset with purification results |
| **`(floors-special)pured-buildings...xlsx`** | **Floor Prediction** | Number of floors | Specialized for floor count models. You need to add the additional UK dataset to your actual image folder with specific names, edit the .xlsx file if necessary. |
| **`(ZFH_to_DHH_no_office)pured-buildings...xlsx`** | **3-Class Building Types** | EFH, DHH, RH (no office) | Residential building classification |
| **`(ZFH_to_DHH)pured-buildings...xlsx`** | **4-Class Building Types** | EFH, DHH, RH, Office | Full building type classification |
| **`window-to-wall-validation-ratios...xlsx`** | **WWR Validation** | Window-to-wall ratios by construction year | Window ratio analysis validation |

**💡 Dataset Selection Guide:**
- **🏠 Building Type Classification**: Use `(ZFH_to_DHH_no_office)` for 3 residential classes or `(ZFH_to_DHH)` for 4 classes including office
- **📊 Floor Prediction**: Use `(floors-special)` dataset for optimal floor count training
- **🪟 Window-Wall Ratio**: Use `window-to-wall-validation...` for WWR analysis
- **🔬 General Experimentation**: Start with main `pured-buildings_data_valid...` dataset

## 🎛️ Customization Options

### Image Quality
```python
"size": "1024x1024"    # Higher quality (uses more API quota)
"size": "640x640"      # Standard quality (recommended)
"size": "512x512"      # Lower quality (saves API quota)
```

### Camera Angle
```python
"pitch": "0"           # Straight ahead
"pitch": "10"          # Slightly upward (good for buildings)
"pitch": "20"          # More upward angle
```

### Processing Speed
```python
time.sleep(0.5)        # Wait 0.5 seconds between requests (default)
time.sleep(1.0)        # Slower, more respectful to API
time.sleep(0.1)        # Faster, but might hit rate limits
```

## 🔍 Address Priority System

The script uses this smart priority system:
1. **First**: Tries to use street address (if it contains numbers)
2. **Backup**: Falls back to GPS coordinates if address is invalid
3. **Skip**: Skips row if neither address nor coordinates are available

## 📊 Understanding Log Output

```
Processing row 1 with coordinates: 48.1351, 11.5820; and address: Dr-Karl-Lexer-Weg 300, Munich
Using lat-long for row 5 due to inefficient address.
Skipping row 8 due to missing location.
Error fetching image for location: Invalid Address; Response Code: 400
```

**Log Messages Explained:**
- **Processing row X**: Normal operation
- **Using lat-long**: Address didn't have house numbers, used coordinates
- **Skipping row**: No address or coordinates available
- **Error fetching**: API couldn't find image for this location




## 🧹 Image Purification (Quality Filtering)

After downloading street view images, you should **filter out non-building images** using the automated image purification script. This removes images that don't actually show buildings (like interiors, landscapes, or irrelevant scenes).

### 🎯 What Image Purification Does

The script uses a **VGG16 model trained on Places365** to automatically:
- ✅ **Identify building-related images**: Houses, apartments, building facades, etc.
- ❌ **Filter out irrelevant images**: Interiors, landscapes, cars, people, etc.
- 📊 **Add validation column**: Marks each image as "Valid", "Not Valid", or "Error"

### 🚀 How to Run Image Purification

**Script Location:** `image_purification.py`

#### Step 1: Update File Paths
```python
# Change this to your Excel file (the one produced by GSV script):
input_excel = "path/to/your/produced_buildings_data.xlsx"

# Change this to your images folder:
image_path = "path/to/your/street_view_images/" + image_path
```

#### Step 2: Run the Script
```bash
python image_purification.py
```

### 📊 Understanding Purification Results

The script adds a **`valid_image`** column to your Excel file with these values:

| Status | Meaning | Action |
|--------|---------|--------|
| **"Valid"** | ✅ Image shows buildings (≥2 building categories in top-4 predictions) | Keep for training |
| **"Not Valid"** | ❌ Image doesn't show relevant buildings | Remove from dataset |
| **"Error"** | 🚨 Could not process image (corrupt/missing file) | Check image file |
| **"No Image"** | 📁 Missing image file path in Excel | Fix data entry |

### 🎛️ Customization Options

#### Adjust Validation Strictness
```python
# Current: Requires at least 2 building categories in top-4 predictions
if sum(label in valid_building_labels for label in top_categories) >= 2:

# More strict: Require 3+ building categories
if sum(label in valid_building_labels for label in top_categories) >= 3:

# Less strict: Require only 1 building category
if sum(label in valid_building_labels for label in top_categories) >= 1:
```

#### Modify Valid Building Categories
The script recognizes these building types:
```python
valid_building_labels = [
    "apartment_building/outdoor", "beach_house", "building_facade", 
    "chalet", "house", "church/outdoor", "cottage", "courthouse", 
    "embassy", "fire_station", "hospital", "mansion", 
    "manufactured_home", "office_building", "palace", "shed", 
    "skyscraper", "tower", "market/outdoor", "inn/outdoor"
    # ... and more
]
```

### 🔍 Reviewing Purification Results

**After purification, manually review some results:**
- Check a few "Not Valid" images to verify filtering accuracy
- Check some "Valid" images to ensure quality
- Look at "Error" cases to fix any data issues

## 🔗 Next Steps

After collecting and purifying your building images:

1. **Filter Dataset**: Remove "Not Valid" and "Error" images from your training data
2. **Quality Check**: Manually review a sample of "Valid" images
3. **Data Preparation**: Ensure cleaned dataset is properly organized
4. **Model Training**: Use the purified data with training scripts in `training_scripts_*/`

📚 **See Also:**
- `README_ModelTraining.md` - Complete training guide with essential configurations

---