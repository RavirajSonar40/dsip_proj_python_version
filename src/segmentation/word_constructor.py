import numpy as np

def reconstruct_words_from_bboxes(sorted_bboxes):
    """
    Groups sorted character bounding boxes into words based on gaps between them.
    Gap threshold rule: max(avg_width * 1.5, fixed_pixel_threshold)
    """
    if not sorted_bboxes:
        return []
        
    avg_width = np.mean([w for (x, y, w, h) in sorted_bboxes])
    fixed_pixel_threshold = 15 # Arbitrary sensible base value
    gap_threshold = max(avg_width * 1.5, fixed_pixel_threshold)
    
    words = []
    current_word_boxes = [sorted_bboxes[0]]
    
    for i in range(1, len(sorted_bboxes)):
        prev_box = current_word_boxes[-1]
        curr_box = sorted_bboxes[i]
        
        prev_x_end = prev_box[0] + prev_box[2]
        curr_x_start = curr_box[0]
        
        gap = curr_x_start - prev_x_end
        
        if gap > gap_threshold:
            # Word boundary
            words.append(current_word_boxes)
            current_word_boxes = [curr_box]
        else:
            current_word_boxes.append(curr_box)
            
    if current_word_boxes:
        words.append(current_word_boxes)
        
    return words
