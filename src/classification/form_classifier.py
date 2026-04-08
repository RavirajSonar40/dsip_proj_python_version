import pytesseract
import os
from src.classification.form_registry import FORM_TYPES
import cv2

# Explicitly set Tesseract path for Windows
pytesseract.pytesseract.tesseract_cmd = r'D:\tesseract_ocr\tesseract.exe'

def classify_form(gray_img):
    """
    Slices the top regions of the image to perform quick OCR and dynamically classify it 
    against the FORM_TYPES registry via keyword scoring.
    """
    h, w = gray_img.shape
    # Scan the top 35% of the image to catch form identifiers
    top_region = gray_img[0:int(h * 0.35), :]
    
    # Apply preprocessing for better OCR
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(top_region)
    
    # PyTesseract for bulk printed text
    text = pytesseract.image_to_string(enhanced).upper()
    
    best_match_id = "SBI_CHEQUE"  # Default fallback
    best_score = 0
    display_name = "Unknown Form"
    
    for form_id, data in FORM_TYPES.items():
        score = sum(1 for keyword in data["keywords"] if keyword.upper() in text)
        if score > best_score:
            best_score = score
            best_match_id = form_id
            display_name = data["name"]
    
    # If no match found, check for partial matches
    if best_score == 0:
        if "PAY" in text and "SLIP" in text:
            return "SBI_PAY_IN_SLIP", "SBI Pay In Slip"
        elif "DEPOSIT" in text:
            return "SBI_PAY_IN_SLIP", "SBI Pay In Slip"
        elif "CHEQUE" in text or "BEARER" in text:
            return "SBI_CHEQUE", "SBI Bank Cheque"
            
    return best_match_id, display_name
