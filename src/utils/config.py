import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
LOGS_DIR = os.path.join(BASE_DIR, 'logs')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# System flags
DEBUG_MODE = True # Toggle for visual debugging via cv2.imshow
ENABLE_LOGGING = True

# Dictionary File
NAMES_DICT_PATH = os.path.join(DATA_DIR, 'names.txt')

# Confidence and thresholds
CNN_CONFIDENCE_THRESHOLD = 0.85
DICT_SIMILARITY_THRESHOLD = 0.85  # rapidfuzz score scale 0-100, we'll use 85
MAX_LENGTH_DIFF_FOR_DICT = 2

# Model paths
CNN_MODEL_WEIGHTS = os.path.join(MODELS_DIR, 'char_cnn_weights.pth')
