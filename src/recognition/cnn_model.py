import torch
import torch.nn as nn
import torch.nn.functional as F

class CharCNN(nn.Module):
    """
    Standard PyTorch CNN for 28x28 grayscale character recognition.
    Classes: 62 (0-9, A-Z, a-z)
    """
    def __init__(self, num_classes=62):
        super(CharCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        
        # 28 -> maxpool -> 14 -> maxpool -> 7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout(x)
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def get_class_mapping():
    """Returns mapping from idx to character for 62 classes."""
    chars = [str(i) for i in range(10)] + \
            [chr(i) for i in range(ord('A'), ord('Z')+1)] + \
            [chr(i) for i in range(ord('a'), ord('z')+1)]
    return chars
    
class WordCRNN(nn.Module):
    """
    CRNN architecture for sequence handwriting recognition (IAM Dataset).
    Expects input shape: (Batch, 1, 32, 128) - grayscale image.
    Outputs sequence logic suited for CTC loss.
    """
    def __init__(self, num_classes=63): # 62 chars + 1 blank for CTC
        super(WordCRNN, self).__init__()
        
        # CNN Backbone
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2) # (16, 64)
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2) # (8, 32)
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        
        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.pool4 = nn.MaxPool2d((2, 1)) # (4, 32)
        
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(512)
        
        self.conv6 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.pool6 = nn.MaxPool2d((2, 1)) # (2, 32)
        
        self.conv7 = nn.Conv2d(512, 512, kernel_size=2, padding=0) # (1, 31)
        
        # RNN sequence part
        self.rnn1 = nn.LSTM(512, 256, bidirectional=True, batch_first=True)
        self.rnn2 = nn.LSTM(512, 256, bidirectional=True, batch_first=True)
        
        # CTC Linear translation
        self.fc = nn.Linear(512, num_classes)
        
    def forward(self, x):
        # 1. CNN Feature Extraction
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool4(F.relu(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.pool6(F.relu(self.conv6(x)))
        x = F.relu(self.conv7(x))
        
        # Shape: (Batch, Channels, H=1, W=31)
        b, c, h, w = x.size()
        assert h == 1, f"Expected height of 1, got {h}"
        
        # Drop H dimension, put W dimension first for RNN: (Batch, W, Channels)
        x = x.squeeze(2).permute(0, 2, 1)
        
        # 2. BiLSTM Sequence Learning
        x, _ = self.rnn1(x)
        x, _ = self.rnn2(x)
        
        # 3. Predict characters (Batch, SeqLen, NumClasses)
        x = self.fc(x)
        
        # To calculate CTC Loss in PyTorch, seqlen must be first (SeqLen, Batch, NumClasses)
        # So we return log_softmax permuted
        x = F.log_softmax(x, dim=2)
        return x.permute(1, 0, 2)
