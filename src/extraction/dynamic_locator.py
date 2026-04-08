import easyocr
import numpy as np

class DynamicLayoutEngine:
    def __init__(self):
        # We reuse EasyOCR for the massive first-pass layout scan
        self.reader = easyocr.Reader(['en'], gpu=False)

    def extract_layout(self, image):
        """
        Scans the whole image and returns a list of dictionaries containing
        bounding boxes and text to serve as the map of the document.
        """
        # EasyOCR readtext returns: [([[x,y], [x,y], [x,y], [x,y]], text, confidence), ...]
        raw_results = self.reader.readtext(image)
        layout_map = []
        
        for bbox, text, conf in raw_results:
            # bbox is a 4-point polygon: top-left, top-right, bottom-right, bottom-left
            # We convert to a simpler (x_min, y_min, x_max, y_max)
            x_min = min(int(p[0]) for p in bbox)
            y_min = min(int(p[1]) for p in bbox)
            x_max = max(int(p[0]) for p in bbox)
            y_max = max(int(p[1]) for p in bbox)
            
            layout_map.append({
                'text': text.strip().upper(),
                'bbox': (x_min, y_min, x_max, y_max),
                'conf': conf
            })
            
        return layout_map

    def find_value_for_anchor(self, layout_map, anchor_keyword, max_dist_y=30, max_dist_x=1200):
        """
        Searches the spatial map for the text immediately to the right of an anchor.
        """
        from rapidfuzz import fuzz
        
        anchor_box = None
        anchor_item = None
        best_match_score = 0
        
        # 1. Fuzzy Find Anchor
        for item in layout_map:
            text = item['text'].upper()
            score = fuzz.partial_ratio(anchor_keyword.upper(), text)
            if score > 80 and score > best_match_score:
                best_match_score = score
                anchor_box = item['bbox']
                anchor_item = item
                
        if not anchor_box:
            return None, 0.0 # Anchor not found
            
        ax_min, ay_min, ax_max, ay_max = anchor_box
        anchor_center_y = (ay_min + ay_max) / 2
        
        value_chunks = []
        confidences = []
        
        # 2. Check if the value is merged into the same block (Hack for when the length of text is much larger than anchor)
        if len(anchor_item['text']) > len(anchor_keyword) + 3:
            # We assume it merged the answer in the same string!
            # Example: "Name: PADALA SURESH"
            # Just grab the right half
            words = anchor_item['text'].split()
            # Heuristically, delete the first word (which is usually the anchor label)
            if len(words) > 1:
                val = " ".join(words[1:])
                # Clean up typical leading junk chars from OCR grids like "I l PADALA SURESH"
                import re
                val = re.sub(r'^[Il1|:;\-\\\s]+', '', val).strip()
                if val:
                    return val, anchor_item['conf']
        
        for item in layout_map:
            if item == anchor_item: continue
                
            vx_min, vy_min, vx_max, vy_max = item['bbox']
            v_center_y = (vy_min + vy_max) / 2
            
            # Condition: Target must be horizontally aligned (within Y tolerance)
            if abs(v_center_y - anchor_center_y) < max_dist_y:
                # Condition: Target must be to the right of the anchor
                if vx_min > ax_min:
                    # Condition: Must not be insanely far away
                    if vx_min - ax_max < max_dist_x:
                        value_chunks.append((vx_min, item['text']))
                        confidences.append(item['conf'])
                        
        if not value_chunks:
            return None, 0.0
            
        # 4. Sort chunks left-to-right to reconstruct sentence perfectly
        value_chunks.sort(key=lambda x: x[0])
        final_text = " ".join([text for _, text in value_chunks])
        
        avg_conf = sum(confidences) / len(confidences)
        return final_text, avg_conf
