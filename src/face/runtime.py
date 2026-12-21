import cv2
import numpy as np
from config import live_config as cfg
from .face_roi import FaceRoiExtractor
from .temporal_buffer import TemporalFaceBuffer
from .mae_inference import MaeDferInference, CLASS_NAMES


class ExpressionStream:
    def __init__(self, models):
        if "mae" not in models:
            models["mae"] = MaeDferInference()
        self.engine = models["mae"]
        self.roi = FaceRoiExtractor()
        self.buffer = TemporalFaceBuffer()
        self.generation = 0
        self.clear()

    def clear(self):
        self.buffer.clear()
        self.last = -float("inf")
        self.smooth = None
        self.result = {}

    def process(self, frame, t, static):
        face = self.roi.detect(frame, t)
        if self.roi.generation != self.generation or not face.valid:
            self.clear()
            self.generation = self.roi.generation
        data = dict(face_detected=face.valid, bbox=face.bbox, static_test=static,
                    reliability=dict(score=None, reliable=False))
        if not face.valid:
            return data, np.zeros((160,160,3), np.uint8)
        self.buffer.add(face.roi_rgb, t)
        data["samples"] = self.buffer.count
        if static or (self.buffer.ready and t-self.last >= 1/cfg.INFERENCE_HZ-1e-6):
            frames = (np.repeat(face.roi_rgb[None], cfg.WINDOW_FRAMES, axis=0)
                      if static else self.buffer.snapshot().frames)
            pred = self.engine.predict(frames, self.generation, self.buffer.span_seconds)
            scores = np.array(pred.probabilities)
            self.smooth = scores if self.smooth is None else self.smooth + cfg.EMA_GAIN*(scores-self.smooth)
            order = self.smooth.argsort()[::-1]
            self.last = t
            x1, y1, x2, y2 = face.bbox
            quality = min(1., min(x2-x1, y2-y1)/cfg.FACE_INPUT_SIZE)
            self.result = dict(raw_expression=CLASS_NAMES[pred.top_indices[0]],
                               stable_expression=CLASS_NAMES[order[0]],
                               label=cfg.LABELS[CLASS_NAMES[order[0]]],
                               top3=[(cfg.LABELS[CLASS_NAMES[i]], self.smooth[i]) for i in order[:3]],
                               probabilities=pred.probabilities, expression_scores=dict(zip(CLASS_NAMES,self.smooth)),
                               mae_ms=pred.latency_ms, reliability=dict(score=quality, reliable=quality >= .5))
        data.update(self.result)
        return data, cv2.cvtColor(face.roi_rgb, cv2.COLOR_RGB2BGR)

    def close(self):
        self.roi.close()
