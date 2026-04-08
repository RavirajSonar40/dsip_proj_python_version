import easyocr
import pytesseract
import cv2
import numpy as np
import os

# Explicitly set Tesseract path for Windows
pytesseract.pytesseract.tesseract_cmd = r'D:\tesseract_ocr\tesseract.exe'

class DualOCREngine:
    def __init__(self):
        # Initialize EasyOCR (Downloads models on first run)
        self.easyocr_reader = easyocr.Reader(['en'], gpu=False) # Configurable flag later
    
    def run_ocr(self, img_crop, field_name="name"):
        """
        Uses EasyOCR for handwriting (Name, Address).
        Uses Tesseract for printed text (fallback / dates / numbers).
        """
        # For boxed digit fields in pay-in slip, use Tesseract with digit-only config
        if field_name.lower() in ['account_no', 'tel', 'amount']:
            # Boost contrast for better digit recognition
            if len(img_crop.shape) == 3:
                img_crop = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
            
            # Apply thresholding
            _, binary = cv2.threshold(img_crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # PSM 6 for uniform block of text, digits only
            config = '--psm 6 -c tessedit_char_whitelist=0123456789'
            text = pytesseract.image_to_string(binary, config=config)
            return text.strip().replace(' ', '').replace('\n', '')
        
        # EasyOCR for handwritten fields
        easyocr_fields = [
            'name', 'address', 'signature_text', 
            'pay_name', 'rupees_text', 'rupees_in_words',
            'bank_name', 'dist', 'ifsc'
        ]
        if field_name.lower() in easyocr_fields:
            result = self.easyocr_reader.readtext(img_crop, detail=0)
            return " ".join(result)
        else:
            # Use PyTesseract for printed/structured Data
            config = '--psm 7' if img_crop.shape[0] < 50 else '--psm 6'
            text = pytesseract.image_to_string(img_crop, config=config)
            return text.strip()
