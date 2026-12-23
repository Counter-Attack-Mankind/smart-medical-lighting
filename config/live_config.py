"""Central settings for the Logitech C920e live expression test."""

from pathlib import Path



PROJECT_ROOT = Path(__file__).resolve().parents[1]

# MediaPipe Face Landmarker
FACE_LANDMARKER_MODEL = PROJECT_ROOT / "models" / "face" / "face_landmarker.task"
FACE_DETECTION_CONFIDENCE = 0.5
FACE_PRESENCE_CONFIDENCE = 0.5
FACE_TRACKING_CONFIDENCE = 0.5
FACE_ROI_EXPANSION = 1.30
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

EMA_GAIN = 0.25
MAX_FACE_GAP = 0.8
ROI_GAIN = 0.25
ANGLE_GAIN = 0.20
SHORT_LOST = 0.30
DISPLAY_SIZE = 256
MAX_ROLL = 40
MAX_PADDING = 0.08
MIN_VISIBLE = 0.94
MIN_EYE_SPAN = 0.10
RELOCK_TOLERANCE = 0.20
RELOCK_ROLL = 12
PREDICTION_TTL = 0.45
MIN_FACE_SIDE = 55
SWITCH_SCALE = 1.65
MIN_IOU = 0.20
MAX_SHIFT = 0.55
MAX_EYE_SHIFT = 0.20
MAX_ROLL_CHANGE = 25
MIN_PROB = 0.20
MIN_MARGIN = 0.04
DECISIVE = 0.75
LABELS = dict(anger="愤怒", disgust="厌恶", fear="恐惧", happiness="开心",
              neutral="中性", sadness="悲伤", surprise="惊讶", contempt="轻蔑",
              anxiety="焦虑", helplessness="无助", disappointment="失望")
