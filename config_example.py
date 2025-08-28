import torch
import os

# Path configuration
VIDEO_PATH = "small_hospital.mp4"
OUTPUT_VIDEO = "output_reid_tracking_444.mp4"
SAVE_CROPS = True
CROP_SAVE_DIR = "person_crops_333"
REID_WEIGHTS_PATH = None

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Detection parameters
DETECTION_SCORE_THR = 0.8

# Tracking parameters
IOU_MATCH_THR = 0.4
COSINE_MATCH_THR = 0.4
MIN_APPEARANCES_TO_CONFIRM = 3
MAX_MISSED_FRAMES = 90
EMBEDDING_SIZE = 512
SIMILARITY_WEIGHT = 0.6
MIN_COMBINED_THR = 0.3

# Processing parameters
UPSCALE_FACTOR = 1.5
LOG_INTERVAL = 50

# Create directories
os.makedirs(CROP_SAVE_DIR, exist_ok=True)