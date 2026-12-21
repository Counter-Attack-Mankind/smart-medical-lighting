from collections import deque
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np
import torch

from .motion import Motion
from .rules import Evidence
from .skeleton import COCO, Tracker, format_clip


class Recognition:
    def __init__(self, model, cfg, labels):
        self.model, self.cfg, self.labels = model, cfg, labels
        self.a = cfg["action"]
        rules = tomllib.loads((Path(__file__).resolve().parents[2]/"config/action_rules.toml").read_text(encoding="utf8"))
        self.targets = {int(k[1:])-1: v for k, v in rules["targets"].items()}
        self.timing, self.geometry = rules["timing"], rules["geometry"]
        for i, (_, kind) in self.targets.items():
            if not 0 <= i < 120 or kind not in self.timing:
                raise ValueError(f"目标配置错误 A{i+1}")
        self.reset()

    def reset(self):
        self.history = deque()
        self.tracker = Tracker(self.cfg["pose"])
        self.motion = Motion(self.cfg["motion"], self.geometry["history"])
        self.last = self.last_seen = None
        self.elapsed = 0
        self.blocked = {}
        self.clear_predictions()

    def clear_predictions(self):
        self.calls_ms = self.prob = self.ema = self.predicted_at = None
        self.top = []
        self.selected = None
        self.reason = "等待连续观测"
        self.candidate = self.pending = None
        self.release()

    def release(self):
        self.current = self.since = self.accepted = self.score = None

    def screen(self, t, prob):
        # Compare with the strongest competitor across all 120 classes.
        self.prob = prob
        order = prob.argsort()[::-1]
        self.top = [(self.labels[i], prob[i]) for i in order[:3]]
        best, second = order[:2]
        alpha = 1 if self.ema is None else 1-np.exp(-(t-self.predicted_at)/self.a["ema_tau"])
        self.ema = prob.copy() if self.ema is None else self.ema+alpha*(prob-self.ema)
        self.predicted_at = t
        self.selected = best if best in self.targets else None
        if self.selected is None:
            return "原始首位不在目标列表"
        if prob[best] < self.a["score"]:
            return "原始得分不足"
        if prob[best]-prob[second] < self.a["margin"]:
            return "原始前两名差距不足"
        rule, kind = self.targets[best]
        reason = Evidence(self.motion, self.geometry).check(rule)
        if reason:
            return reason
        if kind != "event" and (best != self.ema.argmax() or self.ema[best] < self.a["score"]):
            return "等待平滑得分稳定"
        if best in self.blocked:
            return "事件已触发，等待重新激活"
        return ""

    def stabilize(self, t, prob):
        self.reason = self.screen(t, prob)
        candidate = None if self.reason else self.selected
        if candidate != self.candidate:
            self.pending = t
            self.candidate = candidate
        if candidate is None:
            return
        _, kind = self.targets[candidate]
        timing = self.timing[kind]
        if t-self.pending+1e-6 < timing["confirm"]:
            self.reason = "等待连续确认"
            return
        if self.current != candidate:
            self.current, self.since = candidate, t
        self.accepted, self.score = t, float(prob[candidate])
        self.reason = "通过"
        if kind == "event":
            self.blocked[candidate] = t + timing["cooldown"]
            self.candidate = None

    def expire(self, t):
        evidence = Evidence(self.motion, self.geometry)
        for i, until in list(self.blocked.items()):
            if t >= until and evidence.check(self.targets[i][0]):
                del self.blocked[i]
        for i in {self.current, self.candidate} - {None}:
            rule, kind = self.targets[i]
            lost = evidence.check(rule)
            if lost and i == self.candidate:
                self.candidate = None
                self.reason = lost
            if i == self.current:
                # An event has a bounded display time. Other actions need fresh evidence.
                stale = t-self.accepted >= self.timing[kind]["release"]
                if stale or (lost and kind != "event"):
                    self.release()
                    if lost:
                        self.reason = lost

    @torch.inference_mode()
    def update(self, t, points, shape, detected):
        a, p = self.a, self.cfg["pose"]
        valid = points[:, 2] > 0
        x = points[:, :2]*np.array([shape[1], shape[0]])
        if ((self.last is not None and not 0 < t-self.last <= p["max_gap"])
                or (self.last_seen is not None and t-self.last_seen > p["forget"])
                or self.tracker.switched(t, x, valid, shape[0])):
            self.reset()
        elif self.last is not None and t-self.last > p["hold"]:
            # A timestamp gap cannot provide a velocity or a continuous gesture.
            self.motion = Motion(self.cfg["motion"], self.geometry["history"])
            self.clear_predictions()
        self.last = t
        q = self.history
        joints = self.tracker.update(t, points, q)
        scale = self.tracker.estimate_scale(t, x, valid)
        self.motion.update(t, x, points[:, 2], scale, self.tracker.view == "全身可见")
        observed = valid[COCO].any()
        self.status = "已检测" if observed else ("无有效人体观测" if detected else "未检测到人体")
        if observed:
            self.last_seen = t
        if observed or q:
            q.append((t, joints))
        while len(q) > 1 and q[1][0] <= t-a["window"]:
            q.popleft()
        self.elapsed = min(t-q[0][0], a["window"]) if q else 0
        if not observed:
            self.clear_predictions()
            self.reason = self.status
            return self.status
        if self.elapsed+1e-6 < a["window"]:
            return "缓存中" if scale else "数据不足"
        self.expire(t)
        if self.predicted_at is None or t-self.predicted_at+1e-6 >= 1/a["hz"]:
            batch, coverage = format_clip(q, a["window"], a["window"]/a["min_samples"])
            if len(q) < a["min_samples"] or coverage < a["min_coverage"]:
                self.clear_predictions()
                self.reason = "有效序列不足"
                return "数据不足"
            start = perf_counter()
            prob = self.model(torch.from_numpy(batch).cuda()).softmax(-1)[0].cpu().numpy()
            self.calls_ms = 1000*(perf_counter()-start)
            self.stabilize(t, prob)
        if self.current is not None:
            return self.labels[self.current]
        return "无明确动作" if self.motion.scores["可见区域"] is not None else "数据不足"
