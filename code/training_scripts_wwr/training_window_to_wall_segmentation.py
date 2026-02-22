from transformers import SegformerFeatureExtractor, SegformerForSemanticSegmentation
from PIL import Image
import torch
import requests
import numpy as np
import matplotlib.pyplot as plt
import logging
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================
# Configure Logging
# ============================
logging.basicConfig(
    filename="segformer_window_wall_ratio_eval_score_year_+_year_interval.txt",  # Log file name
    level=logging.INFO,  # Log level
    format="%(asctime)s - %(levelname)s - %(message)s"
)

def log_print(message):
    """Logs the message and prints it to the console."""
    logging.info(message)
    print(message)

# Helper function to map a year to its interval
def map_year_to_interval(year, intervals):
    for interval in intervals:
        start, end = map(int, interval.split("-"))
        if start <= year <= end:
            return interval
    return None

# Load pre-trained model and feature extractor
model = SegformerForSemanticSegmentation.from_pretrained("Xpitfire/segformer-finetuned-segments-cmp-facade")
feature_extractor = SegformerFeatureExtractor.from_pretrained("Xpitfire/segformer-finetuned-segments-cmp-facade")
model.eval()

# Map class IDs to labels (CMP Facade dataset has 12 classes)
labels = [
    "unknown",    # 0
    "background", # 1
    "facade",     # 2
    "window",     # 3
    "door",       # 4
    "cornice",    # 5
    "sill",       # 6
    "balcony",    # 7
    "blind",      # 8
    "pillar",     # 9
    "deco",       #10
    "molding",    #11
    "shop"        #12
]

df = pd.read_excel("(ZFH_to_DHH)pured-buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx")  # Load dataset
df = df[df["valid_image"] == "Valid"]  # Use only valid images

expected_df = pd.read_excel("window-to-wall-validation-ratios-categ-by-constr-year.xlsx")  # Replace with the actual path
expected_df = expected_df.dropna(subset=["year_interval", "building_type_german", "window_to_wall_ratio"])
expected_df["year_interval"] = expected_df["year_interval"].astype(str)  # Ensure the "Years" column is a string
intervals = expected_df["year_interval"].tolist()  # List of year intervals
expected_wwr_map = expected_df.set_index(["year_interval", "building_type_german"])["window_to_wall_ratio"].to_dict()  # Replace column names as needed

# Separate lists for each building type
building_type_scores = {
    "EFH": {"actual": [], "expected": []},
    "RH": {"actual": [], "expected": []},
    "DHH": {"actual": [], "expected": []}
}

# Separate lists for each year interval
year_interval_scores = {}

# Separate lists for each building type within year intervals
year_interval_building_type_scores = {}

# Initialize lists to store actual and expected WWR values
actual_wwr_list = []
expected_wwr_list = []

for index, row in df.iterrows():
    image_path = row["Image_File"]
    construction_year = row["baujahr"]  # Replace with the actual column name for construction year
    building_type = row["objekttyp_fein"]  # Replace with the actual column name for building type

    # Map the construction year to its interval
    year_interval = map_year_to_interval(construction_year, intervals)
    if year_interval is None:
        log_print(f"Skipping image {image_path} due to unmatched construction year: {construction_year}")
        continue

    # Check if the building type is EFH, RH, or DHH
    if building_type not in ["EFH", "RH", "DHH"]:
        # log_print(f"Skipping image {image_path} due to unsupported building type: {building_type}")
        continue

    # Get the expected WWR for the year interval and building type
    expected_wwr = expected_wwr_map.get((year_interval, building_type))
    if expected_wwr is None:
        log_print(f"Skipping image {image_path} due to missing expected WWR for interval {year_interval} and type {building_type}")
        continue

    image = Image.open(f"/Users/volkansahin/Desktop/idp-code/data/street_view_images_valid_pitch10_outdoor_addressfirst_v2/{image_path}").convert("RGB")
    log_print(f"Processing image: {image_path}")

    # Preprocess
    inputs = feature_extractor(images=image, return_tensors="pt")

    # Inference
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits  # shape: [1, num_classes, height, width]
        segmentation = logits.argmax(dim=1)[0].cpu().numpy()  # [height, width]

    # WWR Calculation
    window_pixels = np.sum(segmentation == labels.index("window"))
    facade_pixels = np.sum(segmentation == labels.index("facade"))

    if facade_pixels == 0:  # Avoid division by zero
        log_print(f"Skipping image {image_path} due to zero facade pixels")
        continue

    actual_wwr = window_pixels / facade_pixels
    log_print(f"Estimated WWR: {actual_wwr:.3f}")

    # Append to lists
    actual_wwr_list.append(actual_wwr)
    expected_wwr_list.append(expected_wwr)

    # Append to building type-specific lists
    building_type_scores[building_type]["actual"].append(actual_wwr)
    building_type_scores[building_type]["expected"].append(expected_wwr)

    # Append to year interval-specific lists
    if year_interval not in year_interval_scores:
        year_interval_scores[year_interval] = {"actual": [], "expected": []}
    year_interval_scores[year_interval]["actual"].append(actual_wwr)
    year_interval_scores[year_interval]["expected"].append(expected_wwr)

    # Append to year interval + building type combination
    interval_building_key = f"{year_interval}_{building_type}"
    if interval_building_key not in year_interval_building_type_scores:
        year_interval_building_type_scores[interval_building_key] = {"actual": [], "expected": [], "year_interval": year_interval, "building_type": building_type}
    year_interval_building_type_scores[interval_building_key]["actual"].append(actual_wwr)
    year_interval_building_type_scores[interval_building_key]["expected"].append(expected_wwr)

# Calculate total evaluation scores
if actual_wwr_list and expected_wwr_list:
    mae = mean_absolute_error(actual_wwr_list, expected_wwr_list)
    mse = mean_squared_error(actual_wwr_list, expected_wwr_list)

    log_print(f"Total Mean Absolute Error (MAE): {mae:.4f}")
    log_print(f"Total Mean Squared Error (MSE): {mse:.4f}")
else:
    log_print("No valid data to calculate total evaluation scores.")

# Calculate evaluation scores for each building type
for building_type, scores in building_type_scores.items():
    if scores["actual"] and scores["expected"]:
        mae = mean_absolute_error(scores["actual"], scores["expected"])
        mse = mean_squared_error(scores["actual"], scores["expected"])
        log_print(f"{building_type} Mean Absolute Error (MAE): {mae:.4f}")
        log_print(f"{building_type} Mean Squared Error (MSE): {mse:.4f}")
    else:
        log_print(f"No valid data to calculate evaluation scores for building type {building_type}.")

# Calculate evaluation scores for each year interval
log_print("\n=== Year Interval Error Analysis ===")
for year_interval, scores in year_interval_scores.items():
    if scores["actual"] and scores["expected"]:
        mae = mean_absolute_error(scores["actual"], scores["expected"])
        mse = mean_squared_error(scores["actual"], scores["expected"])
        rmse = np.sqrt(mse)
        num_samples = len(scores["actual"])
        mean_actual = np.mean(scores["actual"])
        mean_expected = np.mean(scores["expected"])
        
        # Calculate percentage errors
        mape = np.mean(np.abs((np.array(scores["actual"]) - np.array(scores["expected"])) / np.array(scores["expected"]))) * 100
        mean_bias_percent = ((mean_actual - mean_expected) / mean_expected) * 100
        mae_percent = (mae / mean_expected) * 100
        rmse_percent = (rmse / mean_expected) * 100
        
        log_print(f"Year Interval {year_interval}:")
        log_print(f"  Samples: {num_samples}")
        log_print(f"  Mean Actual WWR: {mean_actual:.4f}")
        log_print(f"  Mean Expected WWR: {mean_expected:.4f}")
        log_print(f"  Mean Absolute Error (MAE): {mae:.4f}")
        log_print(f"  Mean Squared Error (MSE): {mse:.4f}")
        log_print(f"  Root Mean Squared Error (RMSE): {rmse:.4f}")
        log_print(f"  Mean Bias (Actual - Expected): {mean_actual - mean_expected:.4f}")
        log_print(f"  --- Percentage Errors ---")
        log_print(f"  Mean Absolute Percentage Error (MAPE): {mape:.1f}%")
        log_print(f"  MAE as % of Expected WWR: {mae_percent:.1f}%")
        log_print(f"  RMSE as % of Expected WWR: {rmse_percent:.1f}%")
        log_print(f"  Mean Bias as % of Expected WWR: {mean_bias_percent:.1f}%")
        log_print("")
    else:
        log_print(f"No valid data to calculate evaluation scores for year interval {year_interval}.")

# Summary statistics for year intervals
if year_interval_scores:
    log_print("=== Year Interval Summary ===")
    all_intervals = list(year_interval_scores.keys())
    interval_maes = []
    interval_rmses = []
    interval_mapes = []
    interval_expected_means = []
    
    for year_interval, scores in year_interval_scores.items():
        if scores["actual"] and scores["expected"]:
            mae = mean_absolute_error(scores["actual"], scores["expected"])
            rmse = np.sqrt(mean_squared_error(scores["actual"], scores["expected"]))
            mape = np.mean(np.abs((np.array(scores["actual"]) - np.array(scores["expected"])) / np.array(scores["expected"]))) * 100
            mean_expected = np.mean(scores["expected"])
            
            interval_maes.append(mae)
            interval_rmses.append(rmse)
            interval_mapes.append(mape)
            interval_expected_means.append(mean_expected)
    
    if interval_maes:
        # Convert to numpy arrays for calculations
        interval_maes = np.array(interval_maes)
        interval_rmses = np.array(interval_rmses)
        interval_mapes = np.array(interval_mapes)
        interval_expected_means = np.array(interval_expected_means)
        
        # Calculate percentage-based summary statistics
        avg_mae_percent = np.mean((interval_maes / interval_expected_means) * 100)
        avg_rmse_percent = np.mean((interval_rmses / interval_expected_means) * 100)
        
        log_print(f"Best performing interval (lowest MAE): {all_intervals[np.argmin(interval_maes)]} (MAE: {min(interval_maes):.4f})")
        log_print(f"Worst performing interval (highest MAE): {all_intervals[np.argmax(interval_maes)]} (MAE: {max(interval_maes):.4f})")
        log_print(f"Best performing interval (lowest MAPE): {all_intervals[np.argmin(interval_mapes)]} (MAPE: {min(interval_mapes):.1f}%)")
        log_print(f"Worst performing interval (highest MAPE): {all_intervals[np.argmax(interval_mapes)]} (MAPE: {max(interval_mapes):.1f}%)")
        log_print(f"Average MAE across all intervals: {np.mean(interval_maes):.4f}")
        log_print(f"Average RMSE across all intervals: {np.mean(interval_rmses):.4f}")
        log_print(f"Average MAPE across all intervals: {np.mean(interval_mapes):.1f}%")
        log_print(f"Average MAE as % of expected WWR: {avg_mae_percent:.1f}%")
        log_print(f"Average RMSE as % of expected WWR: {avg_rmse_percent:.1f}%")
        log_print(f"Standard deviation of MAE across intervals: {np.std(interval_maes):.4f}")
        log_print(f"Standard deviation of MAPE across intervals: {np.std(interval_mapes):.1f}%")
        log_print(f"Total year intervals processed: {len(interval_maes)}")

# Calculate evaluation scores for each building type within year intervals
log_print("\n=== Building Type within Year Interval Error Analysis ===")
# Group by year interval first, then by building type
year_interval_groups = {}
for key, scores in year_interval_building_type_scores.items():
    year_interval = scores["year_interval"]
    building_type = scores["building_type"]
    
    if year_interval not in year_interval_groups:
        year_interval_groups[year_interval] = {}
    year_interval_groups[year_interval][building_type] = scores

# Sort year intervals chronologically
sorted_intervals = sorted(year_interval_groups.keys(), key=lambda x: int(x.split("-")[0]))

for year_interval in sorted_intervals:
    building_types = year_interval_groups[year_interval]
    log_print(f"\nYear Interval {year_interval}:")
    
    # Calculate summary stats for this interval
    interval_building_maes = []
    interval_building_mapes = []
    
    for building_type in ["DHH", "EFH", "RH"]:  # Ensure consistent order
        if building_type in building_types:
            scores = building_types[building_type]
            if scores["actual"] and scores["expected"]:
                mae = mean_absolute_error(scores["actual"], scores["expected"])
                mse = mean_squared_error(scores["actual"], scores["expected"])
                rmse = np.sqrt(mse)
                num_samples = len(scores["actual"])
                mean_actual = np.mean(scores["actual"])
                mean_expected = np.mean(scores["expected"])
                
                # Calculate percentage errors
                mape = np.mean(np.abs((np.array(scores["actual"]) - np.array(scores["expected"])) / np.array(scores["expected"]))) * 100
                mean_bias_percent = ((mean_actual - mean_expected) / mean_expected) * 100
                mae_percent = (mae / mean_expected) * 100
                rmse_percent = (rmse / mean_expected) * 100
                
                interval_building_maes.append(mae)
                interval_building_mapes.append(mape)
                
                log_print(f"  {building_type}:")
                log_print(f"    Samples: {num_samples}")
                log_print(f"    Mean Actual WWR: {mean_actual:.4f}")
                log_print(f"    Mean Expected WWR: {mean_expected:.4f}")
                log_print(f"    MAE: {mae:.4f} ({mae_percent:.1f}% of expected)")
                log_print(f"    RMSE: {rmse:.4f} ({rmse_percent:.1f}% of expected)")
                log_print(f"    MAPE: {mape:.1f}%")
                log_print(f"    Mean Bias: {mean_actual - mean_expected:.4f} ({mean_bias_percent:.1f}%)")
            else:
                log_print(f"  {building_type}: No valid data")
        else:
            log_print(f"  {building_type}: No data")
    
    # Summary for this interval
    if interval_building_maes:
        log_print(f"  Interval Summary:")
        log_print(f"    Best building type (lowest MAE): {['DHH', 'EFH', 'RH'][np.argmin(interval_building_maes)]} (MAE: {min(interval_building_maes):.4f})")
        log_print(f"    Worst building type (highest MAE): {['DHH', 'EFH', 'RH'][np.argmax(interval_building_maes)]} (MAE: {max(interval_building_maes):.4f})")
        log_print(f"    Average MAE across building types: {np.mean(interval_building_maes):.4f}")
        log_print(f"    Average MAPE across building types: {np.mean(interval_building_mapes):.1f}%")

# Overall building type performance across all intervals
log_print("\n=== Overall Building Type Performance Summary ===")
overall_building_performance = {"DHH": [], "EFH": [], "RH": []}
overall_building_mapes = {"DHH": [], "EFH": [], "RH": []}

for key, scores in year_interval_building_type_scores.items():
    building_type = scores["building_type"]
    if scores["actual"] and scores["expected"]:
        mae = mean_absolute_error(scores["actual"], scores["expected"])
        mape = np.mean(np.abs((np.array(scores["actual"]) - np.array(scores["expected"])) / np.array(scores["expected"]))) * 100
        overall_building_performance[building_type].append(mae)
        overall_building_mapes[building_type].append(mape)

for building_type in ["DHH", "EFH", "RH"]:
    if overall_building_performance[building_type]:
        avg_mae = np.mean(overall_building_performance[building_type])
        avg_mape = np.mean(overall_building_mapes[building_type])
        std_mae = np.std(overall_building_performance[building_type])
        std_mape = np.std(overall_building_mapes[building_type])
        num_intervals = len(overall_building_performance[building_type])
        
        log_print(f"{building_type}:")
        log_print(f"  Average MAE across {num_intervals} intervals: {avg_mae:.4f} (±{std_mae:.4f})")
        log_print(f"  Average MAPE across {num_intervals} intervals: {avg_mape:.1f}% (±{std_mape:.1f}%)")
        log_print(f"  Best interval MAE: {min(overall_building_performance[building_type]):.4f}")
        log_print(f"  Worst interval MAE: {max(overall_building_performance[building_type]):.4f}")
    else:
        log_print(f"{building_type}: No valid data across intervals")