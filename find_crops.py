import cv2
import easyocr

image_path = r"C:\Users\ravir\Downloads\test2.jpg"
img = cv2.imread(image_path)
h, w = img.shape[:2]

reader = easyocr.Reader(['en'], gpu=False)

print("Scanning complete image for relative bounding boxes...")

results = reader.readtext(img)

for bbox, text, conf in results:
    if conf > 0.1:
        x_min = min(p[0] for p in bbox) / w
        y_min = min(p[1] for p in bbox) / h
        x_max = max(p[0] for p in bbox) / w
        y_max = max(p[1] for p in bbox) / h
        print(f"[{y_min:.3f}, {y_max:.3f}, {x_min:.3f}, {x_max:.3f}] - {text}")
    
