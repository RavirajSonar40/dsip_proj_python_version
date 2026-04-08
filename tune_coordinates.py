import cv2
import numpy as np

# Interactive coordinate tuner for pay-in slip
image_path = r"C:\Users\ravir\Downloads\test3.png"

img = cv2.imread(image_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
h, w = gray.shape

print(f"Image dimensions: {w}x{h}")
print("\nCurrent coordinates (as percentages):")

# Current coordinates
coords = {
    "bank_name": (0.05, 0.15, 0.02, 0.60),
    "account_no": (0.32, 0.38, 0.02, 0.95),
    "pay_name": (0.38, 0.46, 0.20, 0.95),
    "tel": (0.46, 0.52, 0.20, 0.95),
    "amount": (0.52, 0.60, 0.10, 0.60),
    "rupees_in_words": (0.60, 0.68, 0.20, 0.95),
}

# Draw rectangles on image
display_img = img.copy()
colors = [(255,0,0), (0,255,0), (0,0,255), (255,255,0), (255,0,255), (0,255,255)]

for idx, (field_name, (y1_pct, y2_pct, x1_pct, x2_pct)) in enumerate(coords.items()):
    y1, y2 = int(y1_pct * h), int(y2_pct * h)
    x1, x2 = int(x1_pct * w), int(x2_pct * w)
    
    color = colors[idx % len(colors)]
    cv2.rectangle(display_img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(display_img, field_name, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    print(f"{field_name}: y1={y1_pct:.2f}, y2={y2_pct:.2f}, x1={x1_pct:.2f}, x2={x2_pct:.2f}")
    print(f"  Pixels: ({x1},{y1}) to ({x2},{y2})")

# Resize for display if too large
max_height = 900
if display_img.shape[0] > max_height:
    scale = max_height / display_img.shape[0]
    new_w = int(display_img.shape[1] * scale)
    display_img = cv2.resize(display_img, (new_w, max_height))

cv2.imshow("Field Extraction Zones", display_img)
print("\nPress any key to close...")
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save annotated image
cv2.imwrite("debug_crops/field_zones.png", display_img)
print("Saved annotated image to debug_crops/field_zones.png")
