import pandas as pd
import requests
import os
import time
import logging

# Set up logging
log_file = "./data/process_log.txt"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file, mode="w"),  # Write logs to a file
        logging.StreamHandler()  # Also output logs to the console
    ]
)

# Function to check if the substring before the first ',' has numeric characters
def has_number_before_comma(address):
    before_comma = address.split(",")[0]  # Get the part before the first ','
    return any(char.isdigit() for char in before_comma)  # Check if it contains any digits

# Google Street View API key
API_KEY = "..."

# Function to fetch and save Street View image using lat, long, or address
def fetch_street_view_image(location, output_dir, image_name):
    base_url = "https://maps.googleapis.com/maps/api/streetview"
    params = {
        "size": "640x640",  # Image size
        "location": location,  # Use lat,long or address
        "key": API_KEY,
        "pitch": "10",
        "return_error_code": "true",  # Ensures an error is returned instead of a gray image if image is not found
        "source": "outdoor",  # Only outdoor images
    }
    
    response = requests.get(base_url, params=params)
    
    if response.status_code == 200:
        image_path = os.path.join(output_dir, image_name)
        with open(image_path, "wb") as f:
            f.write(response.content)
        return image_path
    else:
        logging.error(f"Error fetching image for location: {location}; Response Code: {response.status_code}")
        return None

# Function to fetch metadata using lat, long, or address
def fetch_street_view_metadata(location, output_dir, metadata_file_name):
    base_url = "https://maps.googleapis.com/maps/api/streetview/metadata"
    params = {
        "location": location,  # Use lat,long or address
        "key": API_KEY,
    }
    
    response = requests.get(base_url, params=params)
    
    if response.status_code == 200:
        # Save metadata JSON response
        metadata_path = os.path.join(output_dir, metadata_file_name)
        with open(metadata_path, "w") as f:
            f.write(response.text)
        return response.json()  # Return metadata as a dictionary
    else:
        logging.error(f"Error fetching metadata for location: {location}; Response Code: {response.status_code}")
        return None

# Main function
def fetch_images_and_metadata(xlsx_file, output_dir, output_xlsx):
    # Read the Excel file
    df = pd.read_excel(xlsx_file)
    
    # Add new columns for image file names and metadata
    df["Image_File"] = None
    df["Metadata_Latitude"] = None
    df["Metadata_Longitude"] = None
    df["Metadata_PanoID"] = None
    df["Metadata_Status"] = None
    df["Metadata_Date"] = None
    df["Metadata_File"] = None
    
    # Create output directories if they don't exist
    os.makedirs(output_dir, exist_ok=True)
    metadata_dir = os.path.join(output_dir, "metadata")
    os.makedirs(metadata_dir, exist_ok=True)
    
    for i, row in df.iterrows():
        lat = row.get("lat")
        long = row.get("long")
        address = row.get("Adresse")  # Use the 'Adresse' column
        image_name = f"image_{i + 1}.jpg"
        metadata_file_name = f"metadata_{i + 1}.json"
        
        logging.info(f"Processing row {i+1} with coordinates: {lat}, {long}; and address: {address}")
        
        # Determine location to use check first address, then if not eligible use lat-long
        if pd.notna(address) and has_number_before_comma(address):
            location = address
        elif pd.notna(lat) and pd.notna(long):
            logging.warning(f"using lat-long for row {i+1} due to inefficient address.")
            location = f"{lat},{long}"
        else:
            logging.warning(f"Skipping row {i+1} due to missing location.")
            continue
        
        # Fetch metadata
        metadata = fetch_street_view_metadata(location, metadata_dir, metadata_file_name)
        if metadata:
            df.at[i, "Metadata_Status"] = metadata.get("status")
            df.at[i, "Metadata_File"] = metadata_file_name
            if metadata.get("status") == "OK":
                df.at[i, "Metadata_Latitude"] = metadata.get("location", {}).get("lat")
                df.at[i, "Metadata_Longitude"] = metadata.get("location", {}).get("lng")
                df.at[i, "Metadata_PanoID"] = metadata.get("pano_id")
                df.at[i, "Metadata_Date"] = metadata.get("date")
                # Fetch image if there is an image
                image_path = fetch_street_view_image(location, output_dir, image_name)
                if image_path:
                    df.at[i, "Image_File"] = image_name
            
        # Optional: Add delay to prevent exceeding API rate limits
        time.sleep(0.5)
    
    # Save the updated DataFrame to a new Excel file
    df.to_excel(output_xlsx, index=False)
    logging.info(f"All images, metadata, and updated Excel file saved at: {output_xlsx}")

# Usage
input_xlsx = "./data/buildings_data/IDPgeo_dupli_filtered_v2_same_lnglataddr_filtered.xlsx"  # Input Excel file
output_images_dir = "./data/street_view_images_valid_pitch10_outdoor_addressscript_v2"
output_xlsx_file = "./data/buildings_data/produced_buildings_data_valid_pitch10_outdoor_addressscript_v2.xlsx"

fetch_images_and_metadata(input_xlsx, output_images_dir, output_xlsx_file)
