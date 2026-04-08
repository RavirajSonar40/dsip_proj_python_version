import logging
import os
from datetime import datetime
from src.utils.config import LOGS_DIR

def setup_logger():
    logger = logging.getLogger('PipelineLogger')
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s | %(message)s')
        
        # File handler
        log_file = os.path.join(LOGS_DIR, f'pipeline_{datetime.now().strftime("%Y%m%d")}.log')
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
    return logger

logger = setup_logger()

def log_field_result(field_name, cnn_used, ocr_fallback_used, dict_applied, word_conf, final_text, status="Success"):
    """
    Logs the traceability mapping for a specific field.
    """
    conf_str = f"{word_conf:.2f}" if word_conf is not None else "N/A"
    
    msg = (f"[{field_name.upper()}] "
           f"CNN: {'yes' if cnn_used else 'no'} | "
           f"Confidence: {conf_str} | "
           f"OCR fallback: {'yes' if ocr_fallback_used else 'no'} | "
           f"Dictionary applied: {'yes' if dict_applied else 'no'} | "
           f"Final: \"{final_text}\" | Status: {status}")
    
    logger.info(msg)
