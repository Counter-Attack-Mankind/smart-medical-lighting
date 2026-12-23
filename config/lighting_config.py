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

# (stable expression, confirmed action) -> (brightness %, relative coolness %)
DEMO_TARGETS = {
    ("neutral", "静止"): (45,45),
    ("happiness", "点头"): (100,15),
    ("anxiety", "摇头"): (10,0),
    ("surprise", "双手抱头"): (90,100),
}
DEMO_WINDOW = 2.0
DEMO_EXPRESSION_HOLD = 0.7
DEMO_NEUTRAL_HOLD = 3.0
DEMO_ABSENCE = 2.5
DEMO_MAX_GAP = 0.45
DEMO_INTERVAL = 0.16
DEMO_STEP = 4
DEMO_FADE_MIN = 2.0
DEMO_FADE_MAX = 6.0
DEMO_DEADBAND = 2
FADE_MIN = 4.0
TARGET_TTL = 0.6
ACTIVE_POLL = 1.5
MAX_BACKOFF = 30
