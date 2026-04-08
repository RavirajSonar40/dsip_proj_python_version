import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from src.recognition.cnn_model import CharCNN, WordCRNN
from src.utils.config import CNN_MODEL_WEIGHTS

import os
import cv2
import numpy as np

class IAMWordDataset(Dataset):
    """
    Loads IAM Word-level cursive dataset from D:\\dsip_proj\\iam_words.
    Images resized to (32, 128) with aspect ratio preserved via padding.
    """
    def __init__(self, root_dir=r"D:\dsip_proj\iam_words", transform=None, limit=1000):
        self.root_dir = root_dir
        self.transform = transform
        self.data_paths = []
        self.targets = []
        
        words_txt = os.path.join(root_dir, "words.txt")
        from src.recognition.cnn_model import get_class_mapping
        
        # 0 is reserved for CTC Blank. 1-62 are alphanumeric
        self.char_map = {c: i+1 for i, c in enumerate(get_class_mapping())}
        
        # Read words.txt
        if not os.path.exists(words_txt):
            print(f"Dataset missing at {words_txt}. Reverting to dummy data.")
            self._init_dummy()
            return
            
        print("Parsing IAM words.txt...")
        with open(words_txt, "r") as f:
            lines = f.readlines()
            
        count = 0
        for line in lines:
            if line.startswith("#"): continue
            parts = line.strip().split()
            if len(parts) < 9 or parts[1] == "err": continue
            
            word_id = parts[0]
            word_text = parts[-1]
            
            # Map text to tensor targets
            try:
                target_seq = [self.char_map[c] for c in word_text if c in self.char_map]
            except KeyError:
                continue
                
            if len(target_seq) == 0: continue
            
            # Construct image path
            # id is like a01-000u-00-00
            components = word_id.split("-")
            dir1 = components[0]
            dir2 = f"{components[0]}-{components[1]}"
            img_path = os.path.join(root_dir, "words", dir1, dir2, f"{word_id}.png")
            
            if os.path.exists(img_path):
                self.data_paths.append(img_path)
                self.targets.append(torch.tensor(target_seq, dtype=torch.long))
                count += 1
                if count >= limit: # default load 1000 for local rapid testing
                    break
                    
        print(f"Successfully loaded {len(self.data_paths)} valid IAM word images.")
        self.target_lengths = [len(t) for t in self.targets]

    def _init_dummy(self):
        self.data_paths = None
        self.dummy_data = torch.rand((10, 1, 32, 128))
        self.targets = [torch.randint(1, 62, (torch.randint(4, 10, (1,)).item(),)) for _ in range(10)]
        self.target_lengths = [len(t) for t in self.targets]

    def __len__(self):
        return len(self.targets)
        
    def _pad_resize(self, img):
        # Resize to 128x32 preserving aspect ratio, pad with white (255)
        h, w = img.shape
        target_h, target_w = 32, 128
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        resized = cv2.resize(img, (new_w, new_h))
        canvas = np.ones((target_h, target_w), dtype=np.uint8) * 255
        
        # Center the image
        y_off = (target_h - new_h) // 2
        x_off = (target_w - new_w) // 2
        canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
        
        return canvas

    def __getitem__(self, idx):
        if self.data_paths is None:
            img = self.dummy_data[idx]
        else:
            path = self.data_paths[idx]
            # Load grayscale
            try:
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    img = np.ones((32, 128), dtype=np.uint8) * 255
            except:
                img = np.ones((32, 128), dtype=np.uint8) * 255
                
            img = self._pad_resize(img)
            
            # Convert to PyTorch (C, H, W) and normalize roughly 0.0-1.0
            img = torch.from_numpy(img).unsqueeze(0).float() / 255.0
            
        if self.transform:
            img = self.transform(img)
        return img, self.targets[idx], self.target_lengths[idx]

def collate_fn(batch):
    """
    Pads targets so they can be batched together.
    """
    images, targets, target_lengths = zip(*batch)
    images = torch.stack(images, 0)
    
    # Flatten targets for CTCLoss (requires 1D continuous tensor)
    targets_flat = torch.cat(targets)
    
    return images, targets_flat, torch.tensor(target_lengths, dtype=torch.long)

def train_crnn():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} for CRNN CTC Training")
    
    # 63 classes: 62 alphanumeric + 1 blank required by CTC
    model = WordCRNN(num_classes=63).to(device)
    
    # blank=0 is standard convention for CTC
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    dataset = IAMWordDataset()
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    
    epochs = 5
    print("Starting CRNN Training Loop with CTC Loss...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for images, targets_flat, target_lengths in dataloader:
            images = images.to(device)
            targets_flat = targets_flat.to(device)
            target_lengths = target_lengths.to(device)
            
            optimizer.zero_grad()
            
            # Outputs shape: (SeqLen=31, Batch=4, NumClasses=63)
            outputs = model(images) 
            
            batch_size = images.size(0)
            # Input lengths are static (31) because CNN sequence output shrinks width from 128 -> 31
            input_lengths = torch.full(size=(batch_size,), fill_value=31, dtype=torch.long).to(device)
            
            loss = criterion(outputs, targets_flat, input_lengths, target_lengths)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")
        
    print(f"Saving CRNN model to {CNN_MODEL_WEIGHTS.replace('.pth', '_crnn.pth')}")
    torch.save(model.state_dict(), CNN_MODEL_WEIGHTS.replace('.pth', '_crnn.pth'))
    print("CRNN Train completed")

if __name__ == "__main__":
    train_crnn()
