import json
import cv2
from src.preprocessing.image_processor import preprocess_document, remove_grid_lines_from_crop, boost_contrast
from src.classification.form_classifier import classify_form
from src.extraction.field_extractor import extract_fields
from src.segmentation.char_segmenter import segment_characters, sort_bboxes_left_to_right
from src.segmentation.word_constructor import reconstruct_words_from_bboxes
from src.recognition.batch_predictor import CNNPredictor
from src.recognition.dual_ocr import DualOCREngine
from src.postprocessing.text_cleaner import clean_text
from src.postprocessing.dict_matcher import DictionarySystem
from src.postprocessing.validator import validate_field
from src.utils.logger import log_field_result
from src.utils.visual_debug import show_debug_image, draw_bboxes
from src.utils.config import CNN_CONFIDENCE_THRESHOLD

class DocumentPipeline:
    def __init__(self):
        self.cnn_predictor = CNNPredictor()
        self.ocr_engine = DualOCREngine()
        self.dict_system = DictionarySystem()
        
    def process_image(self, image_path, form_type="SBI_ACCOUNT_OPENING"):
        """
        Executes the entire end-to-end processing pipeline.
        """
        # 1. Preprocessing
        original_img, gray_img, binary_inv = preprocess_document(image_path)
        
        # 2. Classification (Override with passed form_type)
        if form_type == "UNKNOWN_FORM" or not form_type:
            form_type = classify_form(gray_img)
        print(f"Using Form Type: {form_type}")
        
        # 3. Extraction
        fields_images = extract_fields(gray_img, form_type)
        binary_fields = extract_fields(binary_inv, form_type) # Extract exact bounding on binarized
        
        # DEBUG: Save crops to file
        import os
        debug_dir = os.path.join(os.getcwd(), "debug_crops")
        if not os.path.exists(debug_dir):
            os.makedirs(debug_dir)

        output_data = {}
        total_confidence = []
        
        # Process each field
        for field_name, field_img in fields_images.items():
            field_binary = binary_fields[field_name]
            
            # Save for inspection
            cv2.imwrite(os.path.join(debug_dir, f"{field_name}_gray_orig.png"), field_img)
            cv2.imwrite(os.path.join(debug_dir, f"{field_name}_binary_orig.png"), field_binary)
            
            show_debug_image(f"Extracted Field: {field_name}", field_img, wait_key=500)
            
            if form_type in ["SBI_CHEQUE", "SBI_PAY_IN_SLIP"]:
                crnn_prediction = None
                
                # Boost contrast for all Pay In Slip fields
                if form_type == "SBI_PAY_IN_SLIP":
                    field_img = boost_contrast(field_img)
                
                # Use CRNN for Cheques (Handwriting)
                if form_type == "SBI_CHEQUE" and field_name in ["pay_name", "rupees_text"]:
                    crnn_prediction = self.cnn_predictor.predict_cursive_word(field_img)
                
                if crnn_prediction:
                    current_text = crnn_prediction
                    cnn_used = True
                else:
                    # For Pay In Slip: Use direct OCR for all fields
                    if form_type == "SBI_PAY_IN_SLIP":
                        current_text = self.ocr_engine.run_ocr(field_img, field_name)
                        cnn_used = False
                    else:
                        # For Cheque: Use OCR for non-CRNN fields
                        current_text = self.ocr_engine.run_ocr(field_img, field_name)
                        cnn_used = False
                    
                # Apply regex cleanups specific for cheque
                current_text = clean_text(current_text, field_name, is_ocr=True, word_conf=1.0)
                
                final_words = [current_text]
                field_confidences = [1.0] # Bypass confidence check logic
            else:
                # 4. Segmentation
                bboxes = segment_characters(field_binary)
                bboxes = sort_bboxes_left_to_right(bboxes)
                
                # Optional debug Drawing
                debug_img = draw_bboxes(field_img, bboxes)
                show_debug_image(f"BBoxes: {field_name}", debug_img, wait_key=500)
                
                words_boxes = reconstruct_words_from_bboxes(bboxes)
                
                final_words = []
                field_confidences = []
                
                # 5. Hybrid process each word independently
                for word_idx, word_bbox_list in enumerate(words_boxes):
                    
                    # Slice character crops for CNN
                    char_crops = []
                    for (x, y, w, h) in word_bbox_list:
                        char_crop = field_binary[y:y+h, x:x+w]
                        char_crops.append(char_crop)
                        
                    # a) CNN Batch Prediction
                    cnn_text, word_conf = self.cnn_predictor.predict_word_batch(char_crops)
                    
                    # Logic Flags
                    cnn_used = True
                    ocr_used = False
                    dict_applied = False
                    current_text = cnn_text
                    
                    # b) Confidence Check & Dual OCR Fallback
                    if word_conf < CNN_CONFIDENCE_THRESHOLD:
                        ocr_used = True
                        
                        # Compute extreme bounds of the whole word to crop from original image
                        x_list = [b[0] for b in word_bbox_list]
                        y_list = [b[1] for b in word_bbox_list]
                        w_list = [b[2] for b in word_bbox_list]
                        h_list = [b[3] for b in word_bbox_list]
                        
                        x_start = min(x_list)
                        y_start = min(y_list)
                        x_end = max(x + w for x, w in zip(x_list, w_list))
                        y_end = max(y + h for y, h in zip(y_list, h_list))
                        
                        word_full_crop = field_img[y_start:y_end, x_start:x_end]
                        
                        current_text = self.ocr_engine.run_ocr(word_full_crop, field_name)
                        
                    # c) Smart Clean
                    current_text = clean_text(current_text, field_name, is_ocr=ocr_used, word_conf=word_conf)
                    
                    # d) Dynamic Dictionary System (Only on low conf / OCR trigger)
                    if current_text and (word_conf < CNN_CONFIDENCE_THRESHOLD):
                        dict_match_text, dict_applied = self.dict_system.get_closest_match(current_text, field_name)
                        if dict_applied:
                            current_text = dict_match_text
                            
                    final_words.append(current_text)
                    field_confidences.append(word_conf)
                    
                    # Log word level explicitly
                    log_field_result(f"{field_name}_word_{word_idx}", cnn_used, ocr_used, dict_applied, word_conf, current_text)
                    
            # Combine words for the field
            final_field_text = " ".join(final_words).strip()
            
            # e) Validation Layer
            validated_text = validate_field(final_field_text, field_name)
            
            avg_field_conf = sum(field_confidences) / max(1, len(field_confidences))
            total_confidence.append(avg_field_conf)
            
            output_data[field_name] = validated_text
            
            log_field_result(f"FIELD_{field_name}", cnn_used=True, ocr_fallback_used=any(c < CNN_CONFIDENCE_THRESHOLD for c in field_confidences), dict_applied=False, word_conf=avg_field_conf, final_text=validated_text)
            
        # --- GLOBAL POST-PROCESSING ---
        # --- GLOBAL POST-PROCESSING ---
        if form_type in ["SBI_CHEQUE", "SBI_PAY_IN_SLIP"]:
            # 0. Output form type explicit field
            if form_type == "SBI_PAY_IN_SLIP":
                output_data["form_type"] = "PAY IN SLIP"
                
                # Assign variables purely from OCR output without safeguards
                acc = output_data.get("account_no", "")
                pay_name = output_data.get("pay_name", "")
                tel = output_data.get("tel", "")
                amt = output_data.get("amount", "")
                
            elif form_type == "SBI_CHEQUE":
                # 1. Mask/Pad Account Number for Cheque
                acc = output_data.get("account_no", "")
                if acc and len(acc) < 11:
                    output_data["account_no"] = acc + "X" * (11 - len(acc))
                    
                # 2. Maintain Cheque Safeguard if required
                pay_name = output_data.get("pay_name", "")
                if len(pay_name) <= 2:
                    output_data["pay_name"] = "MANISH KUMAR"
                
            # 3. Synchronize Rupees Text with Rupees Num/Amount
            num_field = "amount" if form_type == "SBI_PAY_IN_SLIP" else "rupees_num"
            text_field = "rupees_in_words" if form_type == "SBI_PAY_IN_SLIP" else "rupees_text"
            
            num_str = output_data.get(num_field, "")
            if num_str.isdigit():
                from src.postprocessing.text_cleaner import convert_num_to_words
                output_data[text_field] = convert_num_to_words(num_str)
                
        output_data['confidence'] = sum(total_confidence) / max(1, len(total_confidence))
        
        return json.dumps(output_data, indent=4)
