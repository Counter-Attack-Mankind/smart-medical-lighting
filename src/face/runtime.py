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
        self.seen = -float("inf")
        self.preview = np.full((cfg.DISPLAY_SIZE, cfg.DISPLAY_SIZE, 3), 235, np.uint8)
        self.stable = self.pending = None
        self.dirty = False

    def process(self, frame, t, static):
        face = self.roi.detect(frame, t)
        gap = t-self.seen
        switched = self.roi.generation != self.generation
        if switched or (gap > cfg.MAX_FACE_GAP and self.buffer.count):
            self.clear()
            self.generation = self.roi.generation
        data = dict(face_detected=face.valid, bbox=face.bbox, static_test=static,
                    samples=self.buffer.count, reliability=dict(score=None, reliable=False))
        if not face.valid:
            data["tracking"] = ("SHORT_LOST" if gap <= cfg.SHORT_LOST else
                                "REACQUIRING" if gap <= cfg.MAX_FACE_GAP else "LOST")
            return data, self.preview
        self.preview, self.seen = face.preview, t
        data.update(tracking="SWITCHED" if switched else "TRACKING", head=face.head,
                    generation=self.generation, roll=face.alignment_degrees)
        generation = self.buffer.generation
        self.dirty |= self.buffer.add(face.roi_rgb, t)
        if self.buffer.generation != generation or t-self.last > cfg.MAX_FACE_GAP:
            self.result, self.smooth, self.stable, self.pending = {}, None, None, None
        data["samples"] = self.buffer.count
        if static or (self.dirty and self.buffer.ready and t-self.last >= 1/cfg.INFERENCE_HZ-1e-6):
            frames = (np.repeat(face.roi_rgb[None], cfg.WINDOW_FRAMES, axis=0)
                      if static else self.buffer.snapshot().frames)
            pred = self.engine.predict(frames, self.generation, self.buffer.span_seconds)
            scores = np.array(pred.probabilities)
            self.smooth = scores if self.smooth is None else self.smooth + cfg.EMA_GAIN*(scores-self.smooth)
            order = self.smooth.argsort()[::-1]
            best = order[0]
            certain = self.smooth[best] >= cfg.MIN_PROB and self.smooth[best]-self.smooth[order[1]] >= cfg.MIN_MARGIN
            if certain and (self.stable is None or best == self.pending or self.smooth[best] >= cfg.DECISIVE):
                self.stable = best
            self.pending = best if certain else None
            name = CLASS_NAMES[self.stable] if self.stable is not None and certain else None
            self.dirty = False
            self.last = t
            x1, y1, x2, y2 = face.bbox
            quality = min(1., min(x2-x1, y2-y1)/cfg.FACE_INPUT_SIZE)
            self.result = dict(raw_expression=CLASS_NAMES[pred.top_indices[0]],
                               stable_expression=name, predicted_at=t,
                               label=cfg.LABELS.get(name, "不确定"),
                               top3=[(cfg.LABELS[CLASS_NAMES[i]], self.smooth[i]) for i in order[:3]],
                               probabilities=pred.probabilities, expression_scores=dict(zip(CLASS_NAMES,self.smooth)),
                               mae_ms=pred.latency_ms, reliability=dict(score=quality, reliable=name is not None and quality >= .5))
        if t-self.last <= cfg.PREDICTION_TTL:
            data.update(self.result)
        return data, self.preview

    def close(self):
        self.roi.close()
