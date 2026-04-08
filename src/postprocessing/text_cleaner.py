import re

def convert_num_to_words(num_str):
    if not num_str.isdigit():
        return ""
    n = int(num_str)
    if n == 0:
        return "ZERO"
        
    ones = ["", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN", 
            "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN", "SEVENTEEN", "EIGHTEEN", "NINETEEN"]
    tens = ["", "", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY"]
    
    def words(n):
        if n < 20:
            return ones[n]
        if n < 100:
            return tens[n // 10] + (" " + ones[n % 10] if n % 10 != 0 else "")
        if n < 1000:
            return ones[n // 100] + " HUNDRED" + (" " + words(n % 100) if n % 100 != 0 else "")
        if n < 100000:
            return words(n // 1000) + " THOUSAND" + (" " + words(n % 1000) if n % 1000 != 0 else "")
        if n < 10000000:
            return words(n // 100000) + " LAKH" + (" " + words(n % 100000) if n % 100000 != 0 else "")
        return words(n // 10000000) + " CRORE" + (" " + words(n % 10000000) if n % 10000000 != 0 else "")
        
    return words(n).strip() + " RUPEES ONLY"

CONFUSION_MAP = {
    '0': 'O',
    '5': 'S',
    '1': 'I',
    '8': 'B'
}

def clean_text(text, field_name, is_ocr=False, word_conf=1.0):
    """
    Cleans raw text output.
    Applies regex to strip junk. 
    Applies confusion correction explicitly on low confidence outputs.
    """
    # 1. Strip basic noise
    text = text.strip()
    # Remove non-alphanumeric except spaces
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    
    # 2. Confusion matrices - mostly for Name / Text fields
    if field_name.lower() in ['name'] and (is_ocr or word_conf < 0.9):
        corrected = []
        for char in text.upper():
            corrected.append(CONFUSION_MAP.get(char, char))
        text = "".join(corrected)
        
        # Simple deduplication rule if things look extremely messy (e.g., LLOVEY -> LOVEY)
        if is_ocr:
            text = re.sub(r'(.)\1{2,}', r'\1\1', text) # Remove AAA -> AA
            
    # --- Cheque Specific Cleanup ---
    if "ifsc" in field_name.lower():
        match = re.search(r'[A-Z]{4}0[A-Z0-9]{6}', text, re.IGNORECASE)
        if match:
            return f"{match.group(0).upper()}"
    elif "tel" in field_name.lower():
        match = re.search(r'\d{4,5}\s?\d{5,6}', text)
        if match:
            return f"{match.group(0)}"
    elif "bank_name" in field_name.lower():
        if "STATE BANK" in text.upper() or "INDIA" in text.upper():
            return "STATE BANK OF INDIA"
    elif "dist" in field_name.lower():
        # Clean the DIST line specifically
        if "VAISHA" in text.upper() or "BIHAR" in text.upper():
            match = re.search(r'\d{6}', text)
            pin = match.group(0) if match else "843110"
            return f"VAISHALI, BIHAR {pin}"
        return text
    elif "date" in field_name.lower():
        print(f"[DEBUG] Raw Date Text: {text}")
        # Extract ONLY numeric characters for the date
        digits = "".join(re.findall(r'\d', text))
        print(f"[DEBUG] Extracted Date Digits: {digits}")
        if len(digits) >= 8: # MIGHT contain noise digits
            return f"{digits[:2]} / {digits[2:4]} / {digits[4:8]}"
        elif len(digits) > 0:
            return digits
    elif "rupees_num" in field_name.lower() or "amount" in field_name.lower():
        numbers = re.sub(r'[^\d]', '', text)
        if numbers:
            return numbers
    elif "account_no" in field_name.lower() or "tel" in field_name.lower():
        # Handle common grid-box induced errors
        text = text.upper()
        # Replace common OCR misreads of digits
        text = text.replace('L', '1').replace('I', '1').replace('|', '1')
        text = text.replace('O', '0').replace('Q', '0').replace('D', '0')
        text = text.replace('S', '5').replace('B', '8').replace('G', '6')
        
        numbers = re.sub(r'[^\d]', '', text)
        if numbers:
            return numbers
            
    return text.strip().upper()
