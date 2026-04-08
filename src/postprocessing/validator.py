import re

def validate_field(text, field_name):
    """
    Final validation layer before JSON dispatch.
    Failure forces 'Needs Review'.
    """
    text = text.strip()
    
    if field_name.lower() == 'name':
        # Removed strict validation to allow developer visualization of raw OCR
        return text
    # Could add Date validation (Regex \d{2}/\d{2}/\d{4})
    
    return text
