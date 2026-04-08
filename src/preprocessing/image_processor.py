import cv2
import numpy as np

def preprocess_document(image_path):
    """
    Applies standard preprocessing: grayscale, CLAHE, adaptive thresholding, and noise removal.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
        
    # 1. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    
    # 3. Adaptive Thresholding
    # We invert the binary image since standard contour detection likes white foreground on black background
    thresh = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
                                   
    # 4. Remove noise (median blur)
    denoised = cv2.medianBlur(thresh, 3)
    
    # 5. Remove horizontal and vertical lines (Grid morphological removal)
    # Horizontal lines
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    detect_horizontal = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    cnts = cv2.findContours(detect_horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    for c in cnts:
        cv2.drawContours(denoised, [c], -1, 0, -1)
        
    # Vertical lines
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    detect_vertical = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
    cnts = cv2.findContours(detect_vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    for c in cnts:
        cv2.drawContours(denoised, [c], -1, 0, -1)

    return img, gray, denoised

def boost_contrast(img_gray):
    """
    Apply aggressive contrast enhancement to help OCR read faint handwriting.
    """
    # 1. CLAHE
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8,8))
    cl = clahe.apply(img_gray)
    
    # 2. Rescale to full range [0, 255]
    normalized = cv2.normalize(cl, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    
    return normalized

def remove_grid_lines_from_crop(crop_gray):
    """
    Specifically removes thin grid lines from small crops while preserving handwriting.
    Used for boxed fields like account number and telephone.
    """
    # Inverse binary
    _, thresh = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Remove horizontal lines
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    remove_horiz = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horiz_kernel, iterations=2)
    cnts = cv2.findContours(remove_horiz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    for c in cnts:
        cv2.drawContours(thresh, [c], -1, 0, -1)
        
    # Remove vertical lines
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    remove_vert = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vert_kernel, iterations=2)
    cnts = cv2.findContours(remove_vert, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    for c in cnts:
        cv2.drawContours(thresh, [c], -1, 0, -1)
        
    # Result is inverted binary, so we invert back for EasyOCR or keep it if needed
    result = cv2.bitwise_not(thresh)
    return result
