"""Initial Stage 05.5 demo settings, not clinical prescriptions."""

CONTROL_HZ = 10.0
DEFAULT_LUX = 300.0
MIN_LUX = 0.0
MAX_LUX = 600.0
RISE_RATE_LUX_PER_SECOND = 30.0
FALL_RATE_LUX_PER_SECOND = 30.0

STATE_TARGET_LUX = {
    "tense_active": 200.0,
    "pleasant_active": 300.0,
    "low_negative": 500.0,
    "calm_relaxed": 150.0,
    "neutral": 300.0,
}
REST_INTENT_LUX = 100.0
LIGHTING_REQUEST_LUX = {"off": 0.0, "on": 300.0}
RELATIVE_REQUEST_STEP_LUX = 100.0

# 未标定的理论目标及设备相对映射
K_RANGE = (2700, 6500)
STATE_K = dict(tense_active=3300, pleasant_active=4500, low_negative=5000,
               calm_relaxed=3000, neutral=4000)
POLL_SECONDS = 6
COMMAND_INTERVAL = 1.5
STEP_PERCENT = 5
DEADBAND_PERCENT = 3

# Brightness percent and nominal kelvin, for demonstration only.
DEMO_TARGETS = dict(neutral=(50,4000), pleasant_active=(80,3500),
                    low_negative=(95,5500), tense_active=(30,2800), calm_relaxed=(20,3000))
DEMO_INTERVAL = 0.35
DEMO_DEADBAND = 2
FADE_MIN = 4.0
TARGET_TTL = 0.6
ACTIVE_POLL = 1.5
MAX_BACKOFF = 30
