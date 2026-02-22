import os
import urllib
import urllib.request
import numpy as np
from PIL import Image
from cv2 import resize
import pandas as pd
import logging

from Keras_VGG16_places365.vgg16_places_365 import VGG16_Places365

# Configure logging
logging.basicConfig(
    filename="classification_log_atLeast2_addressfirst.txt",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

model = VGG16_Places365(weights='places')

TEST_IMAGE_URL = 'data/street_view_images_valid_pitch10_outdoor_addressfirst_v2/image_8664.jpg'

# Define valid building-related categories (OLD)
'''valid_building_labels = [
    "apartment_building/outdoor", "beach_house", "cabin/outdoor", "chalet",
    "cottage", "house", "mansion", "manufactured_home", "residential_neighborhood",
    "village", "market/outdoor", "hotel/outdoor", "inn/outdoor",
    "shopping_mall/indoor", "restaurant_patio", "castle", "catacomb",
    "church/outdoor", "mosque/outdoor", "pagoda", "palace", "synagogue/outdoor",
    "temple/asia", "hospital", "garage/outdoor", "industrial_area",
    "building_facade", "construction_site", "courtyard", "tower", "skyscraper"
]'''

valid_building_labels = [
    "apartment_building/outdoor", "beach_house", "building_facade", "chalet", "house",
    "church/outdoor", "cottage", "courthouse", "embassy", "fire_station", "hospital",
    "hangar/outdoor", "hotel/outdoor", "hunting_lodge/outdoor", "mansion", "manufactured_home",
    "motel", "office_building", "palace", "schoolhouse", "shed", "skyscraper", "tower",
    "synagogue/outdoor", "market/outdoor", "inn/outdoor"
]

# load the class label
file_name = 'categories_places365.txt'
classes = list()
with open(file_name) as class_file:
    for line in class_file:
        classes.append(line.strip().split(' ')[0][3:])
classes = tuple(classes)

# Load the Excel file
input_excel = "/Users/volkansahin/Desktop/idp-code/data/street_view_images_valid_pitch10_outdoor_addressfirst_v2/produced_buildings_data_valid_pitch10_outdoor_addressfirst_v2.xlsx"
df = pd.read_excel(input_excel)

# Create a new column for validation
df["valid_image"] = ""

# Process each row in the DataFrame
for index, row in df.iterrows():

    image_path = row["Image_File"]  # Column containing image paths

    # Check if the image path is empty or NaN
    if pd.isna(image_path) or image_path.strip() == "":
        logging.warning(f"Skipping row {index}: Empty image file path")
        df.at[index, "valid_image"] = "No Image"
        continue  # Skip this row and move to the next
    
    image_path = "data/street_view_images_valid_pitch10_outdoor_addressfirst_v2/" + image_path  # Column containing image paths

    try:
        # Load image
        image = Image.open(image_path)

        # Preprocess image
        image = np.array(image, dtype=np.uint8)
        image = resize(image, (224, 224))
        image = np.expand_dims(image, 0)

        # Predict category
        preds = model.predict(image)[0]
        top_preds = np.argsort(preds)[::-1][0:4]  # Get top 4 predictions

        # Get top 4 category names
        top_categories = [classes[i] for i in top_preds]

        # Check if any of the top-4 categories match building labels
        # if any(label in valid_building_labels for label in top_categories):
        if sum(label in valid_building_labels for label in top_categories) >= 2:
            validity_status = "Valid"
        else:
            validity_status = "Not Valid"

        # Update the DataFrame
        df.at[index, "valid_image"] = validity_status

        # Log the classification result
        log_message = f"Row: {index+1} | Image: {image_path} | Top Categories: {top_categories} | Validity: {validity_status}"
        logging.info(log_message)
        print(log_message)

    except Exception as e:
        error_message = f"Error processing {image_path}: {e}"
        logging.error(error_message)
        print(error_message)
        df.at[index, "valid_image"] = "Error"

# Save the updated DataFrame
output_excel = "outputed_file.xlsx"
df.to_excel(output_excel, index=False)
# Final log
final_message = f"Updated file saved as {output_excel}"
logging.info(final_message)
print(final_message)



