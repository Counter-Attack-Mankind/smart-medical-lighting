"""Central settings for the Logitech C920e live expression test."""

from pathlib import Path



PROJECT_ROOT = Path(__file__).resolve().parents[1]

# MediaPipe Face Landmarker
FACE_LANDMARKER_MODEL = PROJECT_ROOT / "models" / "face" / "face_landmarker.task"
FACE_DETECTION_CONFIDENCE = 0.5
FACE_PRESENCE_CONFIDENCE = 0.5
FACE_TRACKING_CONFIDENCE = 0.5
FACE_ROI_EXPANSION = 1.45
FACE_ALIGN_ENABLED = True
FACE_INPUT_SIZE = 160

# Temporal window and real-time inference
FACE_SAMPLE_HZ = 7.5
WINDOW_FRAMES = 16
INFERENCE_HZ = 5.0

# MAE-DFER / MAFW fold 3
CHECKPOINT = PROJECT_ROOT / "models" / "mafw" / "fold03.pth"
CUDA_DEVICE = "cuda:0"
MODEL_MEAN = (0.485, 0.456, 0.406)
MODEL_STD = (0.229, 0.224, 0.225)

RESULTS_DIR = PROJECT_ROOT / "results"

EMA_GAIN = 0.4
MAX_FACE_GAP = 0.5
ROI_GAIN = 0.45
LABELS = dict(anger="愤怒", disgust="厌恶", fear="恐惧", happiness="开心",
              neutral="中性", sadness="悲伤", surprise="惊讶", contempt="轻蔑",
              anxiety="焦虑", helplessness="无助", disappointment="失望")
