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
        self.blocked = {}
        self.last = -np.inf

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

    def classify(self, r, scores):
        c = self.c
        recent = sum(self.q[-1][0]-f[0] <= c["recent"] for f in self.q)

        def cycles(values, span):
            missing = np.flatnonzero(~np.isfinite(values))
            if len(missing):
                values = values[missing[-1]+1:]
            return (len(values) >= 5 and np.ptp(values[-recent:]) >= span*c["recent_ratio"]
                    and reversals(values,span) >= 2)

        trace = np.array([f[1] for f in self.q])
        wrists = trace[:,15:17]
        a,b = wrists[-1]
        raised = r[15:17,1] < r[11:13,1]-c["raised"]
        gap = norm(wrists[:,0]-wrists[:,1], axis=1)
        if np.min(gap[-recent:]) < c["clap_close"] and cycles(gap, c["clap_span"]):
            return "拍手"
        if np.max(gap[-recent:]) < c["near_head"] and any(cycles(axis, c["rub"]) for axis in (wrists[:,0]-wrists[:,1]).T):
            return "揉搓双手"
        for i in range(2):
            if raised[i] and cycles(wrists[:,i,0], c["wave"]):
                return "挥手"
        head = np.array([f[4] for f in self.q])
        for axis, span, label in ((1,c["nod"],"点头"),(0,c["shake"],"摇头")):
            if cycles(head[:,axis],span) or cycles(trace[:,0,axis],span*.55):
                return label
        if cycles(np.array([f[2][0] for f in self.q])/self.q[-1][3], c["sway"]):
            return "身体摇晃"
        if (self.q[-1][3] > self.q[0][3]*c["lean"] and r[0,1] > trace[0,0,1]+c["lean_drop"]):
            return "身体前倾"
        # Elbow flexion distinguishes an arm swing from translating the torso.
        arm = trace[:,11:13]-trace[:,13:15]
        forearm = wrists-trace[:,13:15]
        cosine = (arm*forearm).sum(2)/np.maximum(norm(arm,axis=2)*norm(forearm,axis=2),1e-6)
        flex = (np.ptp(np.arccos(np.clip(cosine,-1,1)), axis=0) > c["fast_flex"]).any()
        if (flex or (scores.get("手腕") or 0) > c["fast_straight"]) and (scores.get("手腕") or 0) >= c["fast"] and (scores.get("肘部") or 0) >= c["fast"]:
            speeds = norm(trace[-1,13:17]-trace[-3,13:17],axis=1)/(self.q[-1][0]-self.q[-3][0])
            return "剧烈上肢活动" if np.all(speeds > c["multi_speed"]) else "快速挥臂"
        if np.maximum(norm(a-r[0]),norm(b-r[0])) < c["near_head"] and (a[0]-r[0,0])*(b[0]-r[0,0]) < 0 and gap[-1] > c["min_hands_span"]:
            return "双手抱头"
        if any(norm(r[i]-r[0]) < c["face"] for i in (15,16,19,20)):
            return "捂脸"
        if raised.any():
            return "双手举起" if raised.all() else "单手举起"
        if ((a[0]-b[0])*(r[11,0]-r[12,0]) < 0 and max(norm(a-r[12]),norm(b-r[11])) < c["chest"]
                and min(a[1],b[1]) > 0 and np.isfinite(r[13:15]).all()):
            return "抱胸"
        if scores and scores["可见区域"] < self.motion["levels"][0] and np.isfinite(r[COCO,0]).sum() >= 4:
            return "静止"

    def update(self, frame, head=None):
        t, x, v = frame.t, frame.x, frame.confidence > 0
        width = norm(x[11]-x[12])
        mode = self.visibility(v, width)
        if mode != "UPPER_BODY" or self.mode != mode:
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
        label = self.classify(r,scores) if len(self.q) >= 3 else None
        if label != self.candidate:
            self.candidate, self.enter = label,t
        c = self.c
        hold = {"静止":c["still"],"捂脸":c["cover_hold"]}.get(label,c["hold"])
        if label in ("点头","摇头","挥手","拍手","揉搓双手","快速挥臂","剧烈上肢活动","身体摇晃"):
            hold = c["dynamic"]
        if label and t-self.enter >= hold and t >= self.blocked.get(label,0):
            if self.current != label:
                self.current, self.since = label,t
            self.last = t
        elif self.current and t-self.last > c["release"]:
            self.blocked[self.current] = t+c["cooldown"]
            self.current = self.since = None
        return scores
