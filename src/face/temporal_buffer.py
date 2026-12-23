"""Monotonic-time sampling for a fixed 16-frame real-time face window."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from config import live_config as cfg


@dataclass(frozen=True)
class WindowSnapshot:
    frames: np.ndarray
    timestamps: tuple
    generation: int

    @property
    def span_seconds(self):
        if len(self.timestamps) < 2:
            return 0.0
        return float(self.timestamps[-1] - self.timestamps[0])


class TemporalFaceBuffer:
    def __init__(
        self,
        max_frames=cfg.WINDOW_FRAMES,
        sample_hz=cfg.FACE_SAMPLE_HZ,
    ):
        self.max_frames = int(max_frames)
        self.sample_period = 1.0 / float(sample_hz)
        self.entries = deque(maxlen=self.max_frames)
        self.next_sample_at = None
        self.generation = 0

    def add(self, roi_rgb, captured_at):
        """Sample at most one real frame for each monotonic sampling deadline."""
        captured_at = float(captured_at)
        if self.entries and not 0 < captured_at-self.entries[-1][0] <= cfg.MAX_FACE_GAP:
            self.clear()
        if self.next_sample_at is None:
            self.next_sample_at = captured_at
        if captured_at + 1e-9 < self.next_sample_at:
            return False

        self.entries.append((captured_at, np.ascontiguousarray(roi_rgb).copy()))
        elapsed_periods = max(
            1,
            int(math.floor((captured_at - self.next_sample_at) / self.sample_period)) + 1,
        )
        self.next_sample_at += elapsed_periods * self.sample_period
        return True

    def clear(self):
        self.entries.clear()
        self.next_sample_at = None
        self.generation += 1
        return self.generation

    @property
    def count(self):
        return len(self.entries)

    @property
    def ready(self):
        return len(self.entries) == self.max_frames

    @property
    def span_seconds(self):
        if len(self.entries) < 2:
            return 0.0
        return float(self.entries[-1][0] - self.entries[0][0])

    def snapshot(self):
        if not self.ready:
            return None
        timestamps = tuple(entry[0] for entry in self.entries)
        frames = np.stack([entry[1] for entry in self.entries], axis=0)
        return WindowSnapshot(
            frames=np.ascontiguousarray(frames),
            timestamps=timestamps,
            generation=self.generation,
        )
