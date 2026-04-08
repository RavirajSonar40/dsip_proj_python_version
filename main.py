import os
import argparse
from src.pipeline import DocumentPipeline

def main():
    parser = argparse.ArgumentParser(description="Automated Bank Document Processing System")
    parser.add_argument('--image', type=str, required=True, help='Path to document image')
    parser.add_argument('--form', type=str, default='AUTO', help='Form type (e.g. SBI_CHEQUE or AUTO for generic detection)')
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: Image {args.image} not found.")
        return
        
    print("Initializing pipeline...")
    pipeline = DocumentPipeline()

    if args.form == "AUTO":
        print("Auto-detecting form type...")
        import cv2
        from src.classification.form_classifier import classify_form
        img = cv2.imread(args.image)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        detected_form, display_name = classify_form(gray)
        args.form = detected_form
        print(f"Detected Form: {display_name} ({detected_form})")

    print(f"Processing Image: {args.image} as {args.form}")
    json_result = pipeline.process_image(args.image, form_type=args.form)
    
    print("\n--- FINAL OUTPUT ---")
    print(json_result)
    print("--------------------")

if __name__ == "__main__":
    main()
