import cv2
from src.extraction.field_extractor import extract_fields

# Quick test to visualize field extraction
image_path = input("Enter pay-in slip image path: ")
img = cv2.imread(image_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

fields = extract_fields(gray, "SBI_PAY_IN_SLIP")

for field_name, crop in fields.items():
    cv2.imshow(f"{field_name}", crop)
    print(f"{field_name}: {crop.shape}")

cv2.waitKey(0)
cv2.destroyAllWindows()
