"""Measured shoulder-relative trajectories. Missing joints break a trace."""
from collections import deque

import numpy as np
from numpy.linalg import norm

from .skeleton import COCO
from .rules import reversals

VIEWS = dict(FULL_BODY="全身", UPPER_BODY="上半身", PARTIAL_BODY="局部", UNAVAILABLE="不可用")


class UpperBody:
    def __init__(self, cfg):
        self.c, self.motion, self.pose = cfg["upper"], cfg["motion"], cfg["pose"]
        self.mode = self.proposed = "UNAVAILABLE"
        self.count = 0
        self.reset()

    def reset(self):
        self.q = deque()
        self.smooth = {}
        self.current = self.candidate = self.since = None
        self.parts = {}
        self.pending = {}
        self.blocked = {}
        self.angles = deque()
        self.lean_reference = None

    def visibility(self, v, width):
        shoulders = v[11:13].all() and width >= self.pose["min_scale_px"]
        if shoulders and v[23:29].all() and v[13:17].sum() >= 2:
            mode = "FULL_BODY"
        elif shoulders and (v[13:17].any() or v[:11].sum() >= 2):
            mode = "UPPER_BODY"
        elif v[COCO].sum() >= 2:
            mode = "PARTIAL_BODY"
        else:
            mode = "UNAVAILABLE"
        self.count = self.count+1 if mode == self.proposed else 1
        self.proposed = mode
        if mode == "UNAVAILABLE" or self.count >= self.c["mode_frames"]:
            self.mode = mode
        return mode

    def intensity(self, t, r, center, width):
        c, m = self.c, self.motion
        scores = {}
        start = next((i for i in reversed(range(len(self.q))) if t-self.q[i][0] >= m["interval"]), None)
        if start is None:
            return scores
        history = list(self.q)[start:]
        past, old, mid, size, *_ = history[0]
        valid = np.isfinite([f[1][:,0] for f in history]).all(0)
        speed = norm(r-old, axis=1)/(t-past)
        speed[~valid] = np.nan
        shift = norm(center-mid)/((width+size)*.5*(t-past))
        gain = 1-np.exp(-(t-self.q[-2][0])/m["smoothing"])
        for key, ids, full in zip(("手腕","肘部","肩部","头部","平移"),
                                  ([15,16],[13,14],[11,12],[0,2,5,7,8],[]), c["speeds"]):
            values = speed[ids] if ids else np.array([shift])
            values = values[np.isfinite(values)]
            if not len(values):
                self.smooth.pop(key, None)
                scores[key] = None
                continue
            raw = np.clip(100*(norm(values)/np.sqrt(len(values))-m["noise"])/full, 0, 100)
            prev = self.smooth.get(key, 0.)
            scores[key] = self.smooth[key] = prev+gain*(raw-prev)
        def average(keys, weights):
            pairs = [(scores[k],w) for k,w in zip(keys,weights) if scores[k] is not None]
            return sum(v*w for v,w in pairs)/sum(w for _,w in pairs) if pairs else None
        scores["可见区域"] = average(scores, c["weights"])
        scores["上肢"] = average(["手腕","肘部"], c["weights"])
        scores["躯干"] = max(scores["肩部"], scores["平移"])
        scores["下肢"] = None
        return scores

    def head_action(self, t, signal):
        c = self.c
        q = self.angles
        if q and t-q[-1][0] > c["head_gap"]:
            q.clear()
        if not np.isfinite(signal).all() or max(abs(signal)) > c["head_max_angle"]:
            return None
        if q:
            gain = 1-np.exp(-(t-q[-1][0])/c["head_tau"])
            signal = q[-1][1]+gain*(signal-q[-1][1])
        q.append((t,signal))
        while t-q[0][0] > c["history"]:
            q.popleft()
        trace = np.array([value for _,value in q])
        span = np.ptp(trace,axis=0)
        recent = np.array([value for stamp,value in q if t-stamp <= c["recent"]])
        if t-q[0][0] >= c["head_min_window"]:
            axis = int(span.argmax())
            threshold = c["shake"] if axis else c["nod"]
            if (span[axis] >= c["head_dominance"]*span[1-axis]
                    and np.ptp(recent[:,axis]) >= threshold*c["recent_ratio"]
                    and reversals(trace[:,axis],threshold) >= c["head_turns"]):
                return "摇头" if axis else "点头"
        if signal[0] >= c["down_angle"] and abs(signal[1]) < c["down_angle"]:
            return "持续低头"

    def arms(self, r, scores, trace, cycles, recent):
        c = self.c
        wrists = trace[:,15:17]
        a,b = wrists[-1]
        raised = r[15:17,1] < r[11:13,1]-c["raised"]
        gap = norm(wrists[:,0]-wrists[:,1], axis=1)
        # Shoulder-elbow-wrist angle, with NaN for an unobserved joint.
        upper = r[11:13]-r[13:15]
        lower = r[15:17]-r[13:15]
        lengths = norm(upper,axis=1)*norm(lower,axis=1)
        angles = np.degrees(np.arccos(np.clip((upper*lower).sum(1)/np.maximum(lengths,1e-6),-1,1)))
        angles[lengths < 1e-6] = np.nan
        nose = r[0]
        hands = r[15:17]
        distance = norm(hands-nose,axis=1)
        tips = norm(r[19:21]-nose,axis=1)
        central = np.fmin(distance,tips) < c["cover_center"]
        if central.all() and np.all(abs(hands[:,0]-nose[0]) < c["face"]):
            return "双手捂脸"
        ears = r[7:9].copy()
        missing = ~np.isfinite(ears[:,0])
        ears[missing] = nose + r[11:13][missing]*.48
        crown = nose-[0,c["crown_height"]]
        near = ((norm(hands-ears,axis=1) <= c["ear_distance"]) |
                (norm(hands-crown,axis=1) <= c["crown_distance"]))
        outward = (r[13:15,0]-nose[0])*np.sign(r[11:13,0]) > c["elbow_out"]
        if (near.all() and outward.all() and (angles <= c["bent_max"]).all()
                and (a[0]-nose[0])*(b[0]-nose[0]) <= 0
                and (gap[-1] > c["min_hands_span"] or (hands[:,1] < nose[1]-c["face"]).all())):
            return "双手抱头"
        if np.min(gap[-recent:]) < c["clap_close"] and cycles(gap, c["clap_span"]):
            return "拍手"
        if np.max(gap[-recent:]) < c["near_head"] and any(cycles(axis, c["rub"]) for axis in (wrists[:,0]-wrists[:,1]).T):
            return "揉搓双手"
        for i in range(2):
            if raised[i] and cycles(wrists[:,i,0], c["wave"]):
                return "挥手"
        # Elbow flexion distinguishes an arm swing from translating the torso.
        arm = trace[:,11:13]-trace[:,13:15]
        forearm = wrists-trace[:,13:15]
        cosine = (arm*forearm).sum(2)/np.maximum(norm(arm,axis=2)*norm(forearm,axis=2),1e-6)
        flex = (np.ptp(np.arccos(np.clip(cosine,-1,1)), axis=0) > c["fast_flex"]).any()
        if (flex or (scores.get("手腕") or 0) > c["fast_straight"]) and (scores.get("手腕") or 0) >= c["fast"] and (scores.get("肘部") or 0) >= c["fast"]:
            speeds = norm(trace[-1,13:17]-trace[-3,13:17],axis=1)/(self.q[-1][0]-self.q[-3][0])
            return "剧烈上肢活动" if np.all(speeds > c["multi_speed"]) else "快速挥臂"
        if central.any():
            return "捂脸"
        if raised.all():
            extended = (angles >= c["extended_min"]) & (hands[:,1] < r[11:13,1]-c["high_wrist"])
            if extended.all() and (r[13:15,1] < r[11:13,1]).all():
                return "双手举起"
            return None
        if raised.any():
            return "单手举起"
        if ((a[0]-b[0])*(r[11,0]-r[12,0]) < 0 and max(norm(a-r[12]),norm(b-r[11])) < c["chest"]
                and min(a[1],b[1]) > 0 and np.isfinite(r[13:15]).all()):
            return "抱胸"

    def confirm(self, part, label, t):
        c = self.c
        if self.pending.get(part, (None,))[0] != label:
            self.pending[part] = (label,t)
        hold = {"静止":c["still"], "持续低头":c["down_hold"], "双手抱头":c["hug_hold"],
                "捂脸":c["cover_hold"], "双手捂脸":c["cover_hold"]}.get(label,c["hold"])
        if label in ("点头","摇头","挥手","拍手","揉搓双手","快速挥臂","剧烈上肢活动","身体摇晃"):
            hold = c["dynamic"]
        old, since, last = self.parts.get(part,(None,None,-np.inf))
        if label and t-self.pending[part][1]+1e-6 >= hold and t >= self.blocked.get(label,0):
            self.parts[part] = (label,since if old == label else t,t)
        elif old and (t-last > c["release"] or (label and label != old)):
            self.blocked[old] = t+c["cooldown"]
            self.parts.pop(part)

    def classify(self, t, r, scores, signal):
        c = self.c
        recent = sum(self.q[-1][0]-f[0] <= c["recent"] for f in self.q)

        def cycles(values, span):
            missing = np.flatnonzero(~np.isfinite(values))
            if len(missing):
                values = values[missing[-1]+1:]
            return (len(values) >= 5 and np.ptp(values[-recent:]) >= span*c["recent_ratio"]
                    and reversals(values,span) >= 2)

        trace = np.array([f[1] for f in self.q])
        head = self.head_action(t, signal)
        arms = self.arms(r,scores,trace,cycles,recent) if len(trace) >= 3 else None
        width = self.q[-1][3]
        torso = None
        if cycles(np.array([f[2][0] for f in self.q])/width, c["sway"]):
            torso = "身体摇晃"
        if self.lean_reference is None and np.isfinite(r[0,1]):
            self.lean_reference = width,r[0,1]
        if self.lean_reference:
            size, y = self.lean_reference
            if width > size*c["lean"] and r[0,1] > y+c["lean_drop"]:
                torso = "身体前倾"
        for part,label in (("head",head),("arms",arms),("torso",torso)):
            self.confirm(part,label,t)
        self.candidate = head or arms or torso
        still = (not self.candidate and scores and scores["可见区域"] < self.motion["levels"][0]
                 and np.isfinite(r[COCO,0]).sum() >= 4)
        self.confirm("body","静止" if still else None,t)
        if not still:
            self.parts.pop("body",None)
        self.current,self.since,_ = next((self.parts[k] for k in ("head","arms","torso","body")
                                         if k in self.parts),(None,None,None))

    def update(self, frame, head=None):
        t, x, v = frame.t, frame.x, frame.confidence > 0
        width = norm(x[11]-x[12])
        mode = self.visibility(v, width)
        if mode not in ("UPPER_BODY","FULL_BODY") or self.mode != mode:
            self.reset()
            return {}
        if self.q and not 0 < t-self.q[-1][0] <= self.pose["hold"]:
            self.reset()
        center = x[11:13].mean(0)
        r = (x-center)/width
        r[~v] = np.nan
        if head is None or not v[0] or norm(x[0]-head[2:]) > width*self.c["face_sync_distance"]:
            signal = (np.nan,np.nan)
        else:
            signal = head[:2]
        self.q.append((t,r,center,width,signal))
        while t-self.q[0][0] > self.c["history"]:
            self.q.popleft()
        scores = self.intensity(t,r,center,width)
        self.classify(t,r,scores,np.asarray(signal))
        return scores
