"""Unified perception runtime and local dashboard parameters."""

# Scheduling targets. Displayed rates always come from runtime measurements.
VISION_CPU_THREADS = 2
CAMERA_TARGET_HZ = 30.0
POSE_TARGET_HZ = 15.0
FACE_TARGET_HZ = 22.0
WEBSOCKET_TARGET_HZ = 10.0
MJPEG_TARGET_HZ = 24.0

# Live camera acquisition. Backend names are resolved only on the matching
# platform, keeping local media input and recognition code platform-neutral.
CAMERA_ID = 1
CAMERA_NAME = "HD Pro Webcam C920"
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_CODEC = "MJPG"
CAMERA_BACKEND_WINDOWS = "DSHOW"
CAMERA_BACKEND_LINUX = "V4L2"
JPEG_QUALITY = 82

# Cache freshness
POSE_RESULT_TTL_SECONDS = 1.0
FACE_RESULT_TTL_SECONDS = 1.0
AUDIO_RESULT_TTL_SECONDS = 1.0
VIDEO_FRAME_TTL_SECONDS = 2.0

# Audio waveform sent to the browser: five seconds are retained, but only a
# peak-preserving compressed envelope is transmitted.
WAVEFORM_SECONDS = 5.0
WAVEFORM_POINTS = 500
WAVEFORM_UPDATE_HZ = 10.0

# Runtime and UI state
HISTORY_LIMIT = 50
THREAD_JOIN_TIMEOUT_SECONDS = 10.0
MIN_SIMULATED_LUX = 0
MAX_SIMULATED_LUX = 600
