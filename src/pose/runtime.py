import tomllib
from pathlib import Path
import cv2
import numpy as np
from .pose import Pose
from .pose_visualizer import POSE_CONNECTIONS
from .skeleton import filter_points
from .action import Recognition
from .upper import UpperBody, VIEWS
from .motion import LEVELS
from .stgcn import load_model

ROOT = Path(__file__).resolve().parents[2]


class BodyStream:
    def __init__(self, models):
        cfg = tomllib.loads((ROOT / "config/settings.toml").read_text("utf8"))
        rows = [line.split("\t") for line in (ROOT / "config/actions.tsv").read_text("utf8").splitlines()]
        if [row[0] for row in rows] != [f"A{i}" for i in range(1, 121)]:
            raise ValueError("NTU120 标签顺序错误")
        if "body" not in models:
            models["body"] = load_model(ROOT / cfg["action"]["weights"])
        self.rec = Recognition(models["body"], cfg, [row[1] for row in rows])
        self.upper = UpperBody(cfg)
        self.head = None
        self.pose = Pose(cfg["pose"])

    def process(self, frame, t, static):
        rec = self.rec
        raw = self.pose.detect(frame, t)
        points = filter_points(raw, self.pose.cfg["confidence"])
        tracker = rec.tracker
        label = rec.update(t, points, frame.shape, raw is not None)
        score = rec.tracker.regions["整体"][1]
        detected = rec.status == "已检测"
        motion = rec.motion
        visible = motion.scores["可见区域"] if detected and not static else None
        data = dict(person_detected=detected, status=rec.status, view=rec.tracker.view,
                    regions=rec.tracker.regions, keypoints=points,
                    posture=motion.frames[-1].pose if detected else None,
                    action=label if rec.current is not None else None,
                    action_status=None if static else label, action_score=rec.score,
                    duration=None if rec.since is None else t-rec.since,
                    action_ms=rec.calls_ms, rejection=rec.reason, top=rec.top,
                    intensity=motion.scores if visible is not None else {},
                    activity_score=None if visible is None else visible/100,
                    motion_state=motion.level if visible is not None else None,
                    reliability=dict(score=score, overall=score, reliable=visible is not None and score >= .2))
        upper = self.upper
        if tracker is not rec.tracker:
            self.upper = upper = UpperBody(rec.cfg)
        hint = self.head
        head = hint[1] if hint and abs(t-hint[0]) <= upper.c["sync"] else None
        scores = upper.update(motion.frames[-1], head)
        mode = upper.proposed if static else upper.mode
        data.update(view=VIEWS[mode], visibility=mode, rule_candidate=upper.candidate,
                    action_source="ST-GCN++" if data["action"] else None)
        if mode != "FULL_BODY" or upper.proposed != mode:
            data.update(action=None, action_source=None, action_score=None, duration=None,
                        action_status=None if static else "数据不足", model_rejection=rec.reason,
                        rejection="连续观测不足")
            if mode == upper.proposed == "UPPER_BODY" and not static:
                visible = scores.get("可见区域")
                # Quality refers to observable upper joints only.
                quality = points[[0,2,5,7,8,11,12,13,14,15,16],2]
                score = min(1., float(quality.sum()/7))
                if visible is not None:
                    data.update(intensity=scores, activity_score=visible/100,
                                motion_state=LEVELS[np.searchsorted(upper.motion["levels"],visible,side="right")],
                                action_status="无明确动作", rejection="动作证据不足")
                else:
                    data.update(intensity={}, activity_score=None, motion_state=None)
                if upper.current:
                    data.update(action=upper.current, action_status=upper.current, action_source="半身规则",
                                duration=t-upper.since, rejection=None)
                elif rec.current is not None and rec.targets[rec.current][0] in {
                        "mouth","read","write","ear","phone","wipe","neck","yawn","stretch"}:
                    data.update(action=label, action_status=label, action_source="ST-GCN++",
                                duration=t-rec.since, action_score=rec.score, rejection=None)
                data["reliability"] = dict(score=score, overall=score, reliable=visible is not None and score >= upper.c["min_quality"])
            elif mode == "UNAVAILABLE" or upper.proposed == "UNAVAILABLE":
                data.update(intensity={}, activity_score=None, motion_state=None,
                            reliability=dict(score=0, overall=0, reliable=False))
            else:
                data["reliability"]["reliable"] = False
                data["posture"] = None
        h, w = frame.shape[:2]
        view = cv2.resize(frame, (960, round(h*960/w)))
        xy = (points[:, :2]*view.shape[1::-1]).astype(int)
        for edge in POSE_CONNECTIONS:
            a, b = edge.start, edge.end
            if points[a, 2] and points[b, 2]:
                cv2.line(view, tuple(xy[a]), tuple(xy[b]), (65,235,105), 2, cv2.LINE_AA)
        for p, valid in zip(xy, points[:, 2]):
            if valid:
                cv2.circle(view, tuple(p), 3, (25,130,255), -1)
        return data, view

    def close(self):
        self.pose.close()
