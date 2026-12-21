import tomllib
from pathlib import Path
import cv2
import numpy as np
from .pose import Pose
from .pose_visualizer import POSE_CONNECTIONS
from .skeleton import filter_points
from .action import Recognition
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
        self.pose = Pose(cfg["pose"])

    def process(self, frame, t, static):
        rec = self.rec
        raw = self.pose.detect(frame, t)
        points = filter_points(raw, self.pose.cfg["confidence"])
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
