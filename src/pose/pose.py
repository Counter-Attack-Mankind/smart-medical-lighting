import cv2
import mediapipe as mp
import numpy as np

from pathlib import Path


class Pose:
    def __init__(self, cfg):
        vision = mp.tasks.vision
        self.cfg = cfg
        self.last_ms = -1
        path = str(Path(__file__).resolve().parents[2] / f"models/pose/pose_landmarker_{cfg['variant']}.task")
        self.detector = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=path),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=cfg["detection"],
                min_pose_presence_confidence=cfg["detection"],
                min_tracking_confidence=cfg["tracking"]))

    def close(self):
        self.detector.close()

    def detect(self, frame, t):
        h, w = frame.shape[:2]
        width = self.cfg["input_width"]
        if width < w:
            frame = cv2.resize(frame, (width, round(h * width / w)))
        rgb = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.last_ms = max(self.last_ms + 1, int(t * 1000))
        poses = self.detector.detect_for_video(rgb, self.last_ms).pose_landmarks
        if not poses:
            return None
        return np.array([(p.x, p.y, p.visibility, p.presence) for p in poses[0]], np.float32)
