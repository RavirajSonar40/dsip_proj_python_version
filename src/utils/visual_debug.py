import cv2
import time
from src.utils.config import DEBUG_MODE

def show_debug_image(title, image, wait_key=0):
    """
    Displays an image if DEBUG_MODE is enabled.
    wait_key=0 waits for any key press.
    wait_key=500 waits 500 ms and continues.
    """
    if DEBUG_MODE:
        cv2.imshow(title, image)
        cv2.waitKey(wait_key)
        # cv2.destroyWindow(title) # Destroying after every show might be jarring, left out to let user close manually or at end

def draw_bboxes(img, bboxes, color=(0, 255, 0), thickness=2):
    """
    Draws a list of bounding boxes on a copy of the image.
    bboxes format: list of (x, y, w, h)
    """
    img_copy = img.copy()
    if len(img_copy.shape) == 2:
        img_copy = cv2.cvtColor(img_copy, cv2.COLOR_GRAY2BGR)
        
    for (x, y, w, h) in bboxes:
        cv2.rectangle(img_copy, (x, y), (x + w, y + h), color, thickness)
        
    return img_copy
