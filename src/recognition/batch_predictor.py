import cv2
import numpy as np
import torch
import torch.nn.functional as F
from src.recognition.cnn_model import CharCNN, WordCRNN, get_class_mapping
from src.utils.config import CNN_MODEL_WEIGHTS

class CNNPredictor:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = CharCNN(num_classes=62).to(self.device)
        self.class_mapping = get_class_mapping()
        
        # Load weights if they exist (graceful fallback)
        try:
            self.model.load_state_dict(torch.load(CNN_MODEL_WEIGHTS, map_location=self.device))
            self.model.eval()
        except FileNotFoundError:
            print(f"Warning: Model weights not found at {CNN_MODEL_WEIGHTS}. Model is untrained.")
            
        # Load CRNN
        self.crnn_model = WordCRNN(num_classes=63).to(self.device)
        self.crnn_loaded = False
        crnn_weights = CNN_MODEL_WEIGHTS.replace('.pth', '_crnn.pth')
        try:
            self.crnn_model.load_state_dict(torch.load(crnn_weights, map_location=self.device))
            self.crnn_model.eval()
            self.crnn_loaded = True
            print("Successfully loaded CRNN weights for cursive handwriting!")
        except FileNotFoundError:
            print(f"CRNN weights not found at {crnn_weights}. Using fallback.")
            
        self.ctc_decoder = {i+1: c for i, c in enumerate(self.class_mapping)}
            
    def normalize_character(self, char_crop):
        """
        Normalizes a character crop: binalizes, pads, centers, and resizes strictly to 28x28.
        """
        # Ensure grayscale format
        if len(char_crop.shape) == 3:
            char_crop = cv2.cvtColor(char_crop, cv2.COLOR_BGR2GRAY)
            
        # Optional: contrast normalization if it isn't binary already
        # We assume input is the inverted binary crop from the segmenter
        
        # Find exact character boundaries to crop away excess
        coords = cv2.findNonZero(char_crop)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            char_crop = char_crop[y:y+h, x:x+w]
            
        # Pad symmetrically to make it square
        h, w = char_crop.shape
        diff = abs(h - w)
        top, bottom, left, right = 0, 0, 0, 0
        if h > w:
            left = diff // 2
            right = diff - left
        else:
            top = diff // 2
            bottom = diff - top
            
        char_crop = cv2.copyMakeBorder(char_crop, top+4, bottom+4, left+4, right+4, 
                                       cv2.BORDER_CONSTANT, value=0) # +4 margin
        
        # Resize to 28x28
        char_crop = cv2.resize(char_crop, (28, 28), interpolation=cv2.INTER_AREA)
        
        # Scale to 0.0 - 1.0 tensor
        tensor = torch.from_numpy(char_crop).float() / 255.0
        return tensor.unsqueeze(0) # [1, 28, 28]

    def predict_word_batch(self, word_crops):
        """
        Takes a list of character crops forming a single word, processes them in a batch, 
        and extracts the result.
        Returns: word_string, word_confidence (mean of char confidences)
        """
        if not word_crops:
            return "", 0.0
            
        # 1. Normalize all characters
        tensors = [self.normalize_character(crop) for crop in word_crops]
        
        # 2. Batch them -> [BatchSize, 1, 28, 28]
        batch_tensor = torch.stack(tensors).to(self.device)
        
        # 3. Predict PyTorch
        with torch.no_grad():
            outputs = self.model(batch_tensor)
            probs = F.softmax(outputs, dim=1)
            char_probs, char_indices = torch.max(probs, dim=1)
            
        char_confidences = char_probs.cpu().numpy()
        char_ids = char_indices.cpu().numpy()
        
        # 4. Reconstruct word
        reconstructed = "".join([self.class_mapping[idx] for idx in char_ids])
        
        # 5. Compute mean word confidence
        word_conf = float(np.mean(char_confidences))
        
        return reconstructed, word_conf
        
    def predict_cursive_word(self, word_crop):
        """
        Runs full horizontal CRNN on the raw Image crop directly natively, 
        reading cursive handwriting with CTC sequence logic.
        """
        if not self.crnn_loaded:
            return None # Force fallback to DualOCR pipeline
            
        if len(word_crop.shape) == 3:
            word_crop = cv2.cvtColor(word_crop, cv2.COLOR_BGR2GRAY)
            
        h, w = word_crop.shape
        target_h, target_w = 32, 128
        scale = min(target_w / w, target_h / h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        
        resized = cv2.resize(word_crop, (new_w, new_h))
        canvas = np.ones((target_h, target_w), dtype=np.uint8) * 255
        
        y_off = (target_h - new_h) // 2
        x_off = (target_w - new_w) // 2
        canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
        
        tensor = torch.from_numpy(canvas).unsqueeze(0).unsqueeze(0).float() / 255.0
        tensor = tensor.to(self.device)
        
        with torch.no_grad():
            outputs = self.crnn_model(tensor)
            
        # Argmax
        _, preds = outputs.max(2) # [SeqLen, Batch]
        preds = preds.transpose(1, 0).contiguous().view(-1) # [SeqLen]
        
        # CTC Decode
        decoded = []
        prev_char = -1
        for p in preds:
            p = p.item()
            if p != 0 and p != prev_char: # 0 is blank
                decoded.append(self.ctc_decoder.get(p, ''))
            prev_char = p
            
        return "".join(decoded)
