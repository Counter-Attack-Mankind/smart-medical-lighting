from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.linalg import norm

LEVELS = ["静止", "极低", "低", "中等", "高", "剧烈"]
MOVEMENT = ["静止", "缓慢移动", "正常移动", "快速移动"]
PARTS = ["头部", "左臂", "右臂", "躯干", "左腿", "右腿"]
GROUPS = ["平移", "上肢", "下肢", "躯干", "头部"]


@dataclass
class Frame:
    t: float
    x: np.ndarray
    confidence: np.ndarray
    scale: float | None
    pose: str
    tilt: float | None


def posture(x, v, size, cfg):
    sides = [i for i in (11, 12) if v[i] and v[i+12]]
    if not size or not sides:
        return ("坐站不确定" if v[11:17].any() else "姿态不确定"), None
    axis = np.mean([x[i+12]-x[i] for i in sides], axis=0)
    tilt = np.degrees(np.arctan2(abs(axis[0]), axis[1]))
    legs = [x[[i, i+2, i+4]] for i in (23, 24) if v[[i, i+2, i+4]].all()]
    if not legs:
        return "坐站不确定", tilt
    hip, knee, ankle = np.mean(legs, axis=0)
    if tilt >= cfg["lying_angle"] and abs(ankle[1]-hip[1]) < size:
        return "躺卧", tilt
    angles = []
    for h, k, a in legs:
        u, w = h-k, a-k
        if min(norm(u), norm(w)) < .08*size:
            return "姿态不确定", tilt
        angles.append(np.degrees(np.arccos(np.clip(u@w/(norm(u)*norm(w)), -1, 1))))
    bend = np.mean(angles)
    height = (knee[1]-hip[1])/size
    if bend < cfg["squat_knee"] and (height < -cfg["squat_height"] or tilt > cfg["squat_tilt"]):
        return "下蹲", tilt
    if tilt > cfg["bend_angle"]:
        return "弯腰", tilt
    if bend < cfg["sit_knee"] or abs(height) < cfg["squat_height"]:
        return "坐姿", tilt
    return "站立", tilt


def mean_available(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


class Motion:
    def __init__(self, cfg, history_seconds):
        self.cfg = cfg
        self.seconds = max(cfg["interval"], history_seconds)
        self.frames = deque()
        self.smooth = {}
        self.source = {}

    def update(self, t, x, confidence, scale, full):
        cfg = self.cfg
        q = self.frames
        self.pose, tilt = posture(x, confidence > 0, scale, cfg)
        q.append(Frame(t, x, confidence, scale, self.pose, tilt))
        while len(q) > 1 and t-q[0].t > self.seconds:
            q.popleft()
        speeds = {}
        # Require uninterrupted measurements over the entire displacement interval.
        common = confidence > 0
        for prev in reversed(q):
            common &= prev.confidence > 0
            if t-prev.t >= cfg["interval"]:
                if scale and prev.scale:
                    delta = (x-prev.x)/((t-prev.t)*(scale+prev.scale)*.5)
                    speeds = velocities(delta, common)
                break
        gain = 1-np.exp(-(t-q[-2].t)/cfg["smoothing"]) if len(q) > 1 else 1
        result = {}
        for part, group in zip(PARTS+["平移"], [4, 1, 1, 3, 2, 2, 0]):
            if part not in speeds:
                result[part] = None
                continue
            speed, source = speeds[part]
            score = float(np.clip(100*(speed-cfg["noise"])/cfg["full_speed"][group], 0, 100))
            last = self.smooth.get(part)
            if last is not None and self.source.get(part) == source:
                score = last + gain*(score-last)
            result[part] = score
            self.source[part] = source
        self.smooth = result.copy()
        result["上肢"] = mean_available([result["左臂"], result["右臂"]])
        result["下肢"] = mean_available([result["左腿"], result["右腿"]])
        pairs = [(result[k], w) for k, w in zip(GROUPS, cfg["weights"]) if result[k] is not None]
        visible = sum(s*w for s, w in pairs)/sum(w for _, w in pairs) if pairs else None
        result["可见区域"] = visible
        result["全身"] = visible if full and all(result[k] is not None for k in PARTS+["平移"]) else None
        self.scores = result
        self.active = [k for k in PARTS if result[k] is not None and result[k] >= cfg["active"]]
        self.level = "数据不足" if visible is None else LEVELS[np.searchsorted(cfg["levels"], visible, side="right")]
        shift = result["平移"]
        self.movement = "—" if shift is None else MOVEMENT[np.searchsorted(cfg["movement"], shift, side="right")]


def velocities(d, v):
    """Select matching reference joints at both endpoints of each displacement."""
    speeds = {}
    for side, label in enumerate(("左", "右")):
        for first, name in ((11+side, "臂"), (23+side, "腿")):
            chain = [i for i in (first, first+2, first+4) if v[i]]
            if len(chain) >= 2:
                relative = d[chain[1:]]-d[chain[0]]
                speeds[label+name] = np.sqrt(np.mean(np.sum(relative**2, axis=1))), chain

    shoulders = [i for i in (11, 12) if v[i]]
    hips = [i for i in (23, 24) if v[i]]
    head = [i for i in (0, 2, 5, 7, 8) if v[i]]
    if head:
        ref = d[shoulders].mean(0) if shoulders else 0
        speeds["头部"] = np.sqrt(np.mean(np.sum((d[head]-ref)**2, axis=1))), (head, shoulders)
    if hips:
        speeds["平移"] = norm(d[hips].mean(0)), hips
    if shoulders:
        # Shoulders alone measure only the observable upper trunk.
        ref = d[hips].mean(0) if hips else 0
        speeds["躯干"] = np.sqrt(np.mean(np.sum((d[shoulders]-ref)**2, axis=1))), (shoulders, hips)
    return speeds
