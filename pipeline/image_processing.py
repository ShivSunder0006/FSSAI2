import cv2
import numpy as np
from pathlib import Path
from typing import Union, Tuple, Optional

def load_image(image_path: Union[str, Path]) -> Optional[np.ndarray]:
    """Load an image from path safely."""
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return None
    return img

def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    """
    Preprocess image for optimal OCR extraction.
    Applies grayscale, denoising, and contrast enhancement (CLAHE).
    """
    # 1. Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
        
    # 2. Denoising
    # Using Non-Local Means Denoising to remove speckles while preserving edges
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    
    # 3. Contrast Enhancement (CLAHE - Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    # 4. Adaptive thresholding (binarization) - Optional, EasyOCR usually handles raw pixels well
    # but Tesseract benefits from it. We'll return the enhanced grayscale image as EasyOCR 
    # performs its own binarization internally.
    
    return enhanced

def crop_ingredient_panel(image: np.ndarray) -> np.ndarray:
    """
    Attempt to find and crop the ingredient panel bounding box.
    Uses edge detection and contour finding.
    Returns the original image if no clear panel is found.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    
    # Blur to remove noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)
    
    # Dilate edges to connect broken parts
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(edges, kernel, iterations=2)
    
    # Find contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return image
        
    # Sort contours by area, keep largest ones
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Assuming the ingredient panel is a relatively large rectangle
        # Minimum area threshold (e.g., 5% of total image area)
        img_area = image.shape[0] * image.shape[1]
        
        if area > 0.05 * img_area:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            
            # If it's roughly a rectangle (4 points) or a complex polygon
            x, y, w, h = cv2.boundingRect(approx)
            
            # Aspect ratio check: Ingredient lists are usually wide rectangles or tall columns
            aspect_ratio = w / float(h)
            
            # Allow wide (text block) or tall (column) bounding boxes
            if 0.2 < aspect_ratio < 5.0:
                # Add a small padding
                padding = 10
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(image.shape[1], x + w + padding)
                y2 = min(image.shape[0], y + h + padding)
                
                return image[y1:y2, x1:x2]
                
    # Fallback: return original if no obvious panel found
    return image

def process_pipeline(image_path: Union[str, Path]) -> Optional[np.ndarray]:
    """Execute the full image processing pipeline."""
    img = load_image(image_path)
    if img is None:
        return None
        
    # Crop to panel (heuristic)
    cropped = crop_ingredient_panel(img)
    
    # Preprocess for OCR
    final_img = preprocess_for_ocr(cropped)
    
    return final_img
