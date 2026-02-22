#!/usr/bin/env python3
"""
Single Image Segmentation Script
This script processes a single image to detect facade and window pixels using SegFormer model.
"""

from transformers import SegformerFeatureExtractor, SegformerForSemanticSegmentation
from PIL import Image
import torch
import numpy as np
import matplotlib.pyplot as plt
import os

def process_single_image(image_path):
    """
    Process a single image to detect facade and window pixels.
    
    Args:
        image_path (str): Path to the image file
    
    Returns:
        dict: Dictionary containing pixel counts and WWR
    """
    
    # Load pre-trained model and feature extractor
    print("Loading SegFormer model...")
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

    # Check if image exists
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Load and preprocess image
    print(f"Processing image: {image_path}")
    image = Image.open(image_path).convert("RGB")
    
    # Get image dimensions
    width, height = image.size
    print(f"Image dimensions: {width} x {height}")

    # Preprocess image
    inputs = feature_extractor(images=image, return_tensors="pt")

    # Perform inference
    print("Running segmentation...")
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits  # shape: [1, num_classes, height, width]
        segmentation = logits.argmax(dim=1)[0].cpu().numpy()  # [height, width]

    # Calculate pixel counts for each class
    class_counts = {}
    for i, label in enumerate(labels):
        count = np.sum(segmentation == i)
        class_counts[label] = count
        if count > 0:
            print(f"{label}: {count} pixels")

    # Calculate facade and window specific metrics
    window_pixels = np.sum(segmentation == labels.index("window"))
    facade_pixels = np.sum(segmentation == labels.index("facade"))
    total_pixels = segmentation.shape[0] * segmentation.shape[1]

    print("\n" + "="*50)
    print("FACADE AND WINDOW ANALYSIS")
    print("="*50)
    print(f"Total pixels in image: {total_pixels:,}")
    print(f"Facade pixels: {facade_pixels:,}")
    print(f"Window pixels: {window_pixels:,}")
    
    if facade_pixels > 0:
        wwr = window_pixels / facade_pixels
        print(f"Window-to-Wall Ratio (WWR): {wwr:.4f}")
    else:
        wwr = 0
        print("Window-to-Wall Ratio (WWR): N/A (no facade detected)")

    # Calculate percentages of total image
    if total_pixels > 0:
        facade_percentage = (facade_pixels / total_pixels) * 100
        window_percentage = (window_pixels / total_pixels) * 100
        print(f"Facade coverage: {facade_percentage:.2f}% of image")
        print(f"Window coverage: {window_percentage:.2f}% of image")

    # Create visualization
    plt.figure(figsize=(15, 5))
    
    # Original image
    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis("off")
    
    # Full segmentation map
    plt.subplot(1, 3, 2)
    plt.imshow(segmentation, cmap="tab20b")
    plt.title("Full Segmentation Map")
    plt.axis("off")
    
    # Facade and window only
    plt.subplot(1, 3, 3)
    facade_window_mask = np.zeros_like(segmentation, dtype=float)  # Start with white (0) for background
    facade_window_mask[segmentation == labels.index("facade")] = 1  # Facade = red (1)
    facade_window_mask[segmentation == labels.index("window")] = 2  # Window = blue (2)
    
    # Create custom colormap: white (0) -> red (1) -> blue (2)
    from matplotlib.colors import ListedColormap
    colors = ['white', 'red', 'blue']
    cmap = ListedColormap(colors)
    
    plt.imshow(facade_window_mask, cmap=cmap, vmin=0, vmax=2)
    plt.title("Background (White) & Facade (Red) & Window (Blue)")
    plt.axis("off")
    
    plt.tight_layout()
    plt.show()

    return {
        "total_pixels": total_pixels,
        "facade_pixels": facade_pixels,
        "window_pixels": window_pixels,
        "wwr": wwr,
        "facade_percentage": facade_percentage if total_pixels > 0 else 0,
        "window_percentage": window_percentage if total_pixels > 0 else 0,
        "class_counts": class_counts
    }

def main():
    """
    Main function to run the single image segmentation.
    """
    # Example image path - update this to your image
    image_path = "/Users/volkansahin/Desktop/idp-code/data/street_view_images_valid_pitch10_outdoor_addressfirst_v2/image_55.jpg"
    
    # You can also specify a different image path as command line argument
    import sys
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    
    try:
        results = process_single_image(image_path)
        
        print("\n" + "="*50)
        print("SUMMARY RESULTS")
        print("="*50)
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Facade pixels: {results['facade_pixels']:,}")
        print(f"Window pixels: {results['window_pixels']:,}")
        print(f"WWR: {results['wwr']:.4f}")
        print(f"Facade coverage: {results['facade_percentage']:.2f}%")
        print(f"Window coverage: {results['window_percentage']:.2f}%")
        
    except Exception as e:
        print(f"Error processing image: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
