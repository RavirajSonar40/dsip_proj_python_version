import cv2
import numpy as np

def segment_characters(field_binary_img):
    """
    Segments a binary cropped image (white text on black background) into character bounding boxes.
    Applies filtering for area/aspect ratio, and morphological closing to reconstruct broken chars.
    """
    # 1. Light closing for broken characters
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(field_binary_img, cv2.MORPH_CLOSE, kernel)
    
    # 2. Find contours
    cnts, _ = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    bboxes = []
    h_img, w_img = field_binary_img.shape
    
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        aspect_ratio = w / float(h)
        
        # 3. Filter noise (small dots, horizontal lines spanning image, etc)
        # These thresholds may need slight tuning based on the actual resolution
        if area > 15 and area < (h_img * w_img * 0.9):
            # Exclude extreme aspect ratios (like long horizontal borders)
            if 0.1 < aspect_ratio < 10.0:
                bboxes.append((x, y, w, h))
                
    # Note: Merged characters vertical projection splitting would be recursive or looped here
    # For now, we capture the bounding boxes. An advanced implementation could split extremely wide boxes.
    
    return bboxes

def sort_bboxes_left_to_right(bboxes):
    """
    Sorts bounding boxes purely left-to-right.
    """
    if not bboxes:
        return []
    return sorted(bboxes, key=lambda b: b[0])
