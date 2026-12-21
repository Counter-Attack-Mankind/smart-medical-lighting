"""Reject implausible raw winners. Distances are measured in body scales."""
import numpy as np
from numpy.linalg import norm


def reversals(values, amplitude):
    """Count complete excursions, ignoring jitter between turning points."""
    low = high = values[0]
    direction = turns = 0
    for value in values:
        low, high = min(low, value), max(high, value)
        if direction <= 0 and value-low >= amplitude:
            turns += int(direction != 0)
            direction, high = 1, value
        elif direction >= 0 and high-value >= amplitude:
            turns += int(direction != 0)
            direction, low = -1, value
    return turns


class Evidence:
    def __init__(self, motion, cfg):
        self.g = cfg
        self.frames = list(motion.frames)
        self.now = self.frames[-1]
        self.scores = motion.scores
        self.good = self.now.confidence >= cfg["quality"]
        self.s = self.now.scale
        self.x = self.now.x/(self.s or 1)
        self.reason = "几何或运动证据不足"

    def trace(self, *ids):
        # Only the continuous suffix is admissible. Never bridge a missing sample.
        start = len(self.frames)
        for f in reversed(self.frames):
            if f.scale is None or not all(f.confidence[i] >= self.g["quality"] for i in ids):
                break
            start -= 1
        fs = self.frames[start:]
        if len(fs) < 3 or self.now.t-fs[0].t < self.g["min_trace"]:
            return None
        ts = np.array([f.t for f in fs])
        pos = np.stack([f.x[list(ids)] for f in fs])/self.s
        return ts, pos

    def recent(self, ts):
        return ts >= self.now.t-self.g["recent"]

    def check(self, rule):
        self.reason = "几何或运动证据不足"
        if not self.s:
            return "缺少可靠人体尺度"
        g, v = self.g, self.good
        if rule in ("nod", "shake") and (self.scores["头部"] or 0) < g["active_head"]:
            return "头部活动不足"
        if rule in ("sit", "stand", "squat", "jump", "stagger", "fall", "kick", "sidekick"):
            ok = self.lower(rule)
        elif rule in ("nod", "shake", "yawn"):
            ok = self.face(rule)
        elif rule in ("clap", "rub", "tear", "read", "raised", "cross", "stretch"):
            ok = self.both(rule)
        else:
            if not (v[15] or v[16]):
                return "手腕不可见或可信度低"
            ok = any(self.hand(rule, i) for i in (15, 16) if v[i])
        return "" if ok else self.reason

    def face(self, rule):
        g, v = self.g, self.good
        if rule == "yawn":
            # Pose has no lip aperture landmarks. Require an observable mouth-cover gesture.
            return any(v[i] and self.hand("mouth", i) for i in (15, 16))
        if not v[0]:
            self.reason = "鼻部观测不足"
            return False
        refs = [i for i in (11, 12) if v[i]] or [i for i in (7, 8) if v[i]]
        if not refs:
            self.reason = "缺少头部参照点"
            return False
        tr = self.trace(0, *refs)
        if tr is None:
            return False
        ts, p = tr
        axis = int(rule == "nod")
        path = p[:, 0, axis]-p[:, 1:, axis].mean(1)
        return (np.ptp(path[self.recent(ts)]) >= g["head_change"]*.5
                and reversals(path, g["head_change"]) >= 1)

    def both(self, rule):
        v, x, g = self.good, self.x, self.g
        if not (v[15] and v[16]):
            self.reason = "双腕观测不足"
            return False
        if rule in ("raised", "cross", "stretch", "read"):
            if not (v[11] and v[12]):
                self.reason = "双肩观测不足"
                return False
            height = x[15:17, 1]-x[11:13, 1]
            if rule == "raised":
                return max(height) < -.08
            if rule == "cross":
                return (v[13] and v[14] and min(height) > -.1 and max(height) < .65
                        and (x[15, 0]-x[16, 0])*(x[11, 0]-x[12, 0]) < 0
                        and norm(x[15]-x[12]) < .65 and norm(x[16]-x[11]) < .65)
            if rule == "read":
                return (min(height) > -.15 and max(height) < .8
                        and norm(x[15]-x[16]) < .85
                        and all(self.hand("phone", i) for i in (15, 16)))
            return max(height) < -.25 and any(self.hand("swing", i) for i in (15, 16))
        tr = self.trace(15, 16)
        if tr is None:
            return False
        ts, p = tr
        rel = p[:, 0]-p[:, 1]
        dist = norm(rel, axis=1)
        recent = self.recent(ts)
        if rule == "clap":
            return (dist.min() < g["wrists"] and reversals(dist, g["wave_span"]) >= 2
                    and np.ptp(dist[recent]) > g["hand_change"])
        if rule == "tear":
            return dist[-1]-dist[recent].min() > g["wave_span"] and dist.min() < g["wrists"]
        return (dist[-1] < g["wrists"] and np.ptp(rel[recent], axis=0).max() > g["hand_change"]
                and max(reversals(a, g["hand_change"]*.6) for a in rel.T) >= 1)

    def hand(self, rule, i):
        x, v, g = self.x, self.good, self.g
        shoulder = i-4
        ref = next((k for k in (shoulder, i-2, 23-shoulder) if v[k]), None)
        if rule in ("wave", "fist", "circle", "swing", "throw"):
            side = "左臂" if i == 15 else "右臂"
            if (self.scores[side] or 0) < g["active_arm"]:
                self.reason = "对应手臂活动不足"
                return False
        if rule in ("head", "ear", "neck", "chest", "back"):
            if rule == "ear":
                return any(v[j] and norm(x[i]-x[j]) < g["ear"] for j in (7, 8))
            if rule == "head":
                return any(v[j] and norm(x[i]-x[j]) < g["contact"] for j in (0, 7, 8))
            if not (v[11] and v[12]):
                return False
            target = x[11:13].mean(0)
            if rule == "neck":
                target = target - [0, .1]
            elif rule == "chest":
                target = target + [0, .27]
            else:
                if not (v[23] and v[24] and v[i-2]):
                    return False
                target = .35*target+.65*x[23:25].mean(0)
                if norm(x[i-2]-target) < .35:
                    return False
            return norm(x[i]-target) < g["contact"]
        if rule in ("mouth", "wipe"):
            refs = [j for j in ((9, 10) if rule == "mouth" else (0,)) if v[j]]
            if not refs:
                self.reason = "口鼻位置不可见"
                return False
            tr = self.trace(i, *refs)
            if tr is None:
                return False
            ts, p = tr
            rel = p[:, 0]-p[:, 1:].mean(1)
            radius = g["mouth"] if rule == "mouth" else g["contact"]
            return (norm(rel[-1]) < radius and
                    np.ptp(rel[self.recent(ts)], axis=0).max() > g["hand_change"])
        if ref is None:
            self.reason = "手臂参照点不足"
            return False
        if rule in ("phone", "write"):
            if ref == i-2 or not v[i-2]:
                return False
            h = x[i, 1]-x[ref, 1]
            if rule == "phone":
                return -.25 < h < .75 and x[i, 1] < x[i-2, 1]-.04
            if not .15 < h < 1:
                return False
        tr = self.trace(i, ref)
        if tr is None:
            return False
        ts, p = tr
        path = p[:, 0]-p[:, 1]
        span = np.ptp(path, axis=0)
        recent = np.ptp(path[self.recent(ts)], axis=0).max()
        if recent < g["hand_change"]:
            self.reason = "手臂近期运动不足"
            return False
        if rule == "write":
            return recent < g["arm_span"]
        if rule == "wave":
            return (path[-1, 1] < .35 and reversals(path[:, 0], g["wave_span"]) >= 1)
        if rule == "circle":
            return span.min() > g["arm_span"] and reversals(path[:, 0], .2) >= 1
        if rule == "fist":
            return path[-1, 1] < .25 and recent > g["wave_span"]
        if rule == "throw":
            return recent > g["arm_span"] and path[:, 1].min() < 0
        if rule == "swing":
            return span.max() > g["arm_span"] and recent > g["wave_span"]*.6
        raise ValueError(f"未知动作规则 {rule}")

    def lower(self, rule):
        g, v = self.g, self.good
        if rule in ("kick", "sidekick"):
            for i, side in ((23, "左腿"), (24, "右腿")):
                if (self.scores[side] or 0) < g["active_leg"]:
                    continue
                tr = self.trace(i, i+2, i+4)
                if tr is None:
                    continue
                ts, p = tr
                leg = p[:, 2]-p[:, 0]
                recent = self.recent(ts)
                axis = abs(leg[-1, 0]) if rule == "sidekick" else norm(leg[-1])
                speed = np.ptp(leg[recent], axis=0).max()/max(np.ptp(ts[recent]), .001)
                if (axis > g["leg_span"] and speed > g["leg_speed"]
                        and np.ptp(norm(leg, axis=1)) > .12):
                    return True
            self.reason = "缺少连续快速伸腿证据"
            return False
        if not v[[11, 12, 23, 24]].all():
            self.reason = "肩髋观测不足"
            return False
        if rule == "jump":
            tr = self.trace(23, 24, 27, 28)
            if tr is None:
                self.reason = "髋部或双脚观测不足"
                return False
            ts, p = tr
            y = p[self.recent(ts), :, 1]
            return np.min(y[0]-y.min(0)) > g["jump_height"]
        if rule in ("sit", "stand", "squat"):
            before, after = {"sit": ("站立", "坐姿"), "stand": ("坐姿", "站立"),
                             "squat": ("站立", "下蹲")}[rule]
            self.reason = "缺少连续姿态转换"
            if self.now.pose != after:
                return False
            for i in (25, 26):
                tr = self.trace(11, 12, 23, 24, i, i+2)
                if tr is None:
                    continue
                ts, p = tr
                y = p[:, 2:4, 1].mean(1)
                direction = -1 if rule == "stand" else 1
                if any(f.pose == before and direction*(y[-1]-h) > g["transition"]
                       for f, h in zip(self.frames[-len(ts):], y)):
                    return True
            return False
        tr = self.trace(11, 12, 23, 24)
        if tr is None:
            return False
        ts, p = tr
        center = p.mean(1)
        if rule == "stagger":
            return (v[25:27].all() and reversals(center[:, 0], .18) >= 1
                    and np.ptp(center[self.recent(ts), 0]) > .1 and self.now.tilt > 12)
        self.reason = "缺少快速下降与躯干倾转"
        return any(self.now.t-f.t <= g["fall_seconds"]
                   and center[-1, 1]-c[1] > g["fall_drop"]
                   and self.now.tilt-f.tilt > g["fall_angle"]
                   for f, c in zip(self.frames[-len(ts):], center))
