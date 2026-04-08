import numpy as np

# Coordinates defined as (y1_pct, y2_pct, x1_pct, x2_pct)
# This mapping needs to be tuned for the specific form layout.
FORM_CONFIGS = {
    "SBI_ACCOUNT_OPENING": {
        # Format: (y1_pct, y2_pct, x1_pct, x2_pct)
        "name": (0.24, 0.31, 0.10, 0.90),
        "dob": (0.31, 0.38, 0.10, 0.45),
        "address": (0.38, 0.45, 0.10, 0.90),
        "city": (0.45, 0.52, 0.10, 0.45),
        "pan": (0.52, 0.60, 0.65, 0.95),
    },
    "SBI_CHEQUE": {
        "bank_name": (0.04, 0.22, 0.04, 0.37),
        "dist": (0.10, 0.15, 0.34, 0.52),
        "tel": (0.13, 0.20, 0.34, 0.47),
        "ifsc": (0.13, 0.20, 0.47, 0.66),
        "date": (0.05, 0.20, 0.73, 0.99),
        "rupees_text": (0.34, 0.50, 0.14, 0.66),
        "rupees_num": (0.43, 0.57, 0.77, 0.92),
        "account_no": (0.59, 0.68, 0.10, 0.22),
    },
    "SBI_PAY_IN_SLIP": {
        "bank_name": (0.05, 0.15, 0.02, 0.60),
        "account_no": (0.32, 0.38, 0.02, 0.95),
        "pay_name": (0.38, 0.46, 0.20, 0.95),
        "tel": (0.46, 0.52, 0.20, 0.95),
        "amount": (0.52, 0.60, 0.10, 0.60),
        "rupees_in_words": (0.60, 0.68, 0.20, 0.95),
    }
}

def extract_fields(img, form_type="SBI_ACCOUNT_OPENING"):
    """
    Extracts crops of the fields based on relative coordinates.
    Returns a dictionary of {field_name: cropped_image_array}
    """
    fields = {}
    config = FORM_CONFIGS.get(form_type)
    
    if not config:
        config = FORM_CONFIGS["SBI_ACCOUNT_OPENING"] # Fallback
        
    h, w = img.shape[:2]
    
    for field_name, (y1_pct, y2_pct, x1_pct, x2_pct) in config.items():
        y1, y2 = int(y1_pct * h), int(y2_pct * h)
        x1, x2 = int(x1_pct * w), int(x2_pct * w)
        
        # Crop using numpy slicing
        crop = img[y1:y2, x1:x2]
        fields[field_name] = crop
        
    return fields
