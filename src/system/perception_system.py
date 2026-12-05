"""Shared-device perception runtime with latest-result caches."""

import copy
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil

from config import audio_config as audio_cfg
from config import fusion_config as fusion_cfg
from config import face_config as face_cfg
from config import lighting_config as lighting_cfg
from config import pose_config as pose_cfg
from config import system_config as cfg
from src.acquisition.camera import Camera
from src.audio.audio_analyzer import AudioAnalyzer
from src.audio.audio_detector import AudioDetector
from src.face.face_analyzer import FaceAnalyzer
from src.face.face_detector import FaceDetector
from src.face.face_visualizer import draw_face
from src.pose.pose_analyzer import PoseAnalyzer
from src.pose.pose_detector import PoseDetector
from src.pose.pose_visualizer import draw_pose
from src.system.fusion_analyzer import FusionAnalyzer
from src.system.lighting_controller import LightingController
from src.system.media_source import MediaFileSource


class RateMeter:
    def __init__(self, window_seconds=2.0):
        self.window_seconds = window_seconds
        self.times = deque()
        self.lock = threading.Lock()

    def tick(self, timestamp=None):
        timestamp = time.perf_counter() if timestamp is None else timestamp
        with self.lock:
            self.times.append(float(timestamp))
            self._trim(timestamp)

    def _trim(self, timestamp):
        while self.times and timestamp - self.times[0] > self.window_seconds:
            self.times.popleft()

    def value(self, timestamp=None):
        timestamp = time.perf_counter() if timestamp is None else timestamp
        with self.lock:
            self._trim(timestamp)
            if len(self.times) < 2:
                return 0.0
            duration = self.times[-1] - self.times[0]
            return float((len(self.times) - 1) / duration) if duration > 0 else 0.0


class PerceptionSystem:
    """Load each model once and share cached results between all clients."""

    def __init__(
        self,
        camera_factory=Camera,
        pose_detector_factory=PoseDetector,
        face_detector_factory=FaceDetector,
        audio_detector_factory=AudioDetector,
        pose_analyzer_factory=PoseAnalyzer,
        face_analyzer_factory=FaceAnalyzer,
        audio_analyzer_factory=AudioAnalyzer,
    ):
        self.camera_factory = camera_factory
        self.pose_detector_factory = pose_detector_factory
        self.face_detector_factory = face_detector_factory
        self.audio_detector_factory = audio_detector_factory
        self.pose_analyzer_factory = pose_analyzer_factory
        self.face_analyzer_factory = face_analyzer_factory
        self.audio_analyzer_factory = audio_analyzer_factory

        self.lock = threading.RLock()
        self.analysis_lock = threading.Lock()
        self.frame_condition = threading.Condition(threading.Lock())
        self.head_roi_condition = threading.Condition(threading.Lock())
        self.head_roi_cache = {}
        self.stop_event = threading.Event()
        self.threads = []
        self.running = False
        self.status = "stopped"
        self.start_time = None
        self.latest_frame = None
        self.frame_sequence = 0

        self.camera = None
        self.pose_detector = None
        self.face_detector = None
        self.audio_detector = None
        self.pose_analyzer = None
        self.face_analyzer = None
        self.audio_analyzer = None
        self.media_source = None
        self.source_spec = {"type": "live", "path": None, "name": "Live camera and microphone"}
        self.source_revision = 0
        self.owned_media_path = None
        self.fusion_analyzer = FusionAnalyzer()
        self.fusion = self.fusion_analyzer.analyze(None, None, None, time.perf_counter())
        self.lighting_controller = LightingController()

        self.records = {"pose": None, "face": None, "audio": None}
        self.placeholder_jpeg = {
            "pose": self._placeholder_jpeg("POSE UNAVAILABLE"),
            "face": self._placeholder_jpeg("FACE UNAVAILABLE"),
        }
        self.jpeg = {
            "pose": {"data": self.placeholder_jpeg["pose"], "captured_at": 0.0, "version": 0},
            "face": {"data": self.placeholder_jpeg["face"], "captured_at": 0.0, "version": 0},
        }
        self.waveform = np.empty(0, dtype=np.float32)
        self.compressed_waveform = []
        self.waveform_end_time = None
        self.waveform_duration = 0.0
        self.last_waveform_update = 0.0
        self.waveform_limit = int(cfg.WAVEFORM_SECONDS * audio_cfg.SAMPLE_RATE)
        self.history = deque(maxlen=cfg.HISTORY_LIMIT)
        self.last_event_key = None
        self.last_semantic_alert_signature = None
        self.errors = {}
        self.lighting = self.lighting_controller.snapshot()
        self.camera_rate = RateMeter()
        self.pose_rate = RateMeter()
        self.face_rate = RateMeter()
        self.process = psutil.Process()
        self.process.cpu_percent(None)
        self.performance = {
            "host_cpu_percent": 0.0,
            "host_memory_percent": float(psutil.virtual_memory().percent),
            "process_cpu_percent": 0.0,
            "process_memory_mb": float(self.process.memory_info().rss / (1024 * 1024)),
            "camera_fps": 0.0,
            "pose_fps": 0.0,
            "face_fps": 0.0,
        }

    @staticmethod
    def _placeholder_jpeg(text):
        image = np.full((cfg.CAMERA_HEIGHT, cfg.CAMERA_WIDTH, 3), 235, dtype=np.uint8)
        cv2.putText(
            image, text, (80, cfg.CAMERA_HEIGHT // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 90, 90), 2,
        )
        ok, encoded = cv2.imencode(".jpg", image)
        return encoded.tobytes() if ok else b""

    @staticmethod
    def _json_safe(value):
        if isinstance(value, np.ndarray):
            return [PerceptionSystem._json_safe(item) for item in value.tolist()]
        if isinstance(value, np.generic):
            return PerceptionSystem._json_safe(value.item())
        if isinstance(value, dict):
            return {str(key): PerceptionSystem._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, deque)):
            return [PerceptionSystem._json_safe(item) for item in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    def add_event(self, event_type, message, target_lux=None, deduplicate=True):
        key = (event_type, message, target_lux)
        with self.lock:
            if deduplicate and key == self.last_event_key:
                return False
            now = datetime.now()
            self.history.appendleft({
                "timestamp": now.isoformat(timespec="seconds"),
                "time": now.strftime("%H:%M:%S"),
                "type": event_type,
                "event": message,
                "target_lux": int(target_lux) if target_lux is not None else None,
            })
            self.last_event_key = key
        return True

    def _record_error(self, module, error):
        message = f"{type(error).__name__}: {error}"
        with self.lock:
            self.errors[module] = message
            if self.running:
                self.status = "degraded"
        self.add_event("system_error", f"{module}不可用：{message}")

    def start(self):
        with self.lock:
            if self.running:
                return
            self.status = "starting"
            self.start_time = time.perf_counter()
            self.stop_event.clear()
            self.errors.clear()

        try:
            self.camera = (
                self.camera_factory(
                    camera_id=cfg.CAMERA_ID,
                    width=cfg.CAMERA_WIDTH,
                    height=cfg.CAMERA_HEIGHT,
                    target_fps=cfg.CAMERA_TARGET_HZ,
                    codec=cfg.CAMERA_CODEC,
                    device_name=cfg.CAMERA_NAME,
                )
                if self.source_spec["type"] == "live"
                else MediaFileSource(self.source_spec["path"], audio_cfg.SAMPLE_RATE, audio_cfg.BLOCK_SIZE)
            )
            self.media_source = self.camera if isinstance(self.camera, MediaFileSource) else None
        except Exception as error:
            self._record_error("camera", error)
            self.camera = None

        if self.camera is not None:
            pose_detector = None
            try:
                pose_detector = self.pose_detector_factory()
                self.pose_analyzer = self.pose_analyzer_factory()
                self.pose_detector = pose_detector
            except Exception as error:
                self._record_error("pose", error)
                if pose_detector is not None:
                    try:
                        pose_detector.close()
                    except Exception as close_error:
                        self._record_error("pose_cleanup", close_error)
                self.pose_detector = None
                self.pose_analyzer = None
            face_detector = None
            try:
                face_detector = self.face_detector_factory()
                self.face_analyzer = self.face_analyzer_factory()
                self.face_detector = face_detector
            except Exception as error:
                self._record_error("face", error)
                if face_detector is not None:
                    try:
                        face_detector.close()
                    except Exception as close_error:
                        self._record_error("face_cleanup", close_error)
                self.face_detector = None
                self.face_analyzer = None

        audio_detector = None
        try:
            enable_audio = self.source_spec["type"] == "live" or bool(self.media_source and self.media_source.has_audio)
            if not enable_audio:
                raise LookupError("media has no audio track")
            if self.source_spec["type"] == "live":
                audio_detector = self.audio_detector_factory()
            else:
                try:
                    audio_detector = self.audio_detector_factory(start_microphone=False)
                except TypeError:
                    audio_detector = self.audio_detector_factory()
            audio_analyzer = self.audio_analyzer_factory()
            self.audio_detector = audio_detector
            self.audio_analyzer = audio_analyzer
        except LookupError:
            self.audio_detector = self.audio_analyzer = None
        except Exception as error:
            self._record_error("audio", error)
            if audio_detector is not None:
                try:
                    audio_detector.close()
                except Exception as close_error:
                    self._record_error("audio_cleanup", close_error)
            self.audio_detector = None
            self.audio_analyzer = None

        workers = [("system-monitor", self._monitor_loop), ("fusion-lighting", self._fusion_loop)]
        if self.camera is not None:
            workers.append(("camera-capture", self._camera_loop))
        if self.pose_detector is not None:
            workers.append(("pose-inference", self._pose_loop))
        if self.face_detector is not None:
            workers.append(("face-inference", self._face_loop))
        if self.audio_detector is not None:
            workers.append(("audio-perception", self._audio_loop))
        self.threads = [
            threading.Thread(target=target, name=name, daemon=True)
            for name, target in workers
        ]
        with self.lock:
            self.running = True
            self.status = "running" if workers and not self.errors else "degraded"
        for thread in self.threads:
            thread.start()
        self.add_event("system", "统一感知系统已启动")

    def _camera_loop(self):
        interval = 1.0 / cfg.CAMERA_TARGET_HZ
        next_time = time.perf_counter()
        try:
            while not self.stop_event.is_set():
                item = self.camera.read()
                if item is None:
                    self.stop_event.wait(0.005)
                    continue
                frame, captured_at = item if isinstance(item, tuple) else (item, time.perf_counter())
                with self.frame_condition:
                    self.frame_sequence += 1
                    self.latest_frame = (self.frame_sequence, captured_at, frame)
                    self.frame_condition.notify_all()
                self.camera_rate.tick(captured_at)
                next_time += interval
                delay = next_time - time.perf_counter()
                if delay > 0:
                    self.stop_event.wait(delay)
                else:
                    next_time = time.perf_counter()
        except Exception as error:
            self._record_error("camera", error)

    def _monitor_loop(self):
        while not self.stop_event.is_set():
            now = time.perf_counter()
            memory = psutil.virtual_memory()
            process_memory = self.process.memory_info().rss
            performance = {
                "host_cpu_percent": float(psutil.cpu_percent(None)),
                "host_memory_percent": float(memory.percent),
                "process_cpu_percent": float(self.process.cpu_percent(None)),
                "process_memory_mb": float(process_memory / (1024 * 1024)),
                "camera_fps": self.camera_rate.value(now),
                "pose_fps": self.pose_rate.value(now),
                "face_fps": self.face_rate.value(now),
            }
            with self.lock:
                self.performance = performance
            self.stop_event.wait(1.0)

    def _fusion_loop(self):
        interval = 1.0 / lighting_cfg.CONTROL_HZ
        fusion_interval = 1.0 / fusion_cfg.FUSION_HZ
        next_fusion = 0.0
        while not self.stop_event.is_set():
            now = time.perf_counter()
            with self.lock:
                if now >= next_fusion:
                    old_state = self.fusion.get("confirmed_state")
                    pose = self._module_snapshot("pose", now, cfg.POSE_RESULT_TTL_SECONDS)
                    face = self._module_snapshot("face", now, cfg.FACE_RESULT_TTL_SECONDS)
                    audio = self._module_snapshot("audio", now, cfg.AUDIO_RESULT_TTL_SECONDS)
                    temporal_active = self.source_spec["type"] != "image" and not bool(self.media_source and self.media_source.paused)
                    self.fusion = self.fusion_analyzer.analyze(pose, face, audio, now, temporal_active)
                    state_changed = old_state != self.fusion.get("confirmed_state")
                    alerts = self.fusion.get("semantic", {}).get("alerts", [])
                    alert_signature = tuple(
                        (item["category"], tuple(item.get("matched_phrases", ())))
                        for item in alerts
                    )
                    new_alerts = alerts if alert_signature and alert_signature != self.last_semantic_alert_signature else []
                    self.last_semantic_alert_signature = alert_signature or None
                    next_fusion = now + fusion_interval
                else:
                    state_changed, new_alerts = False, []
                old_target = self.lighting.get("target_lux")
                self.lighting = self.lighting_controller.update(self.fusion, now)
                changed = old_target != self.lighting.get("target_lux")
                lighting = copy.deepcopy(self.lighting)
            if changed:
                self.add_event("lighting_auto", lighting["reason"], lighting["target_lux"])
            if state_changed:
                self.add_event("fusion_state", f"confirmed state: {self.fusion['confirmed_state']}")
            for alert in new_alerts:
                self.add_event(
                    "semantic_alert", f"semantic alert: {alert['category']}",
                    deduplicate=False,
                )
            self.stop_event.wait(interval)

    def _get_latest_frame(self, last_sequence):
        with self.frame_condition:
            updated = self.frame_condition.wait_for(
                lambda: self.stop_event.is_set()
                or (self.latest_frame is not None and self.latest_frame[0] != last_sequence),
                timeout=0.2,
            )
            if (
                not updated
                or self.stop_event.is_set()
                or self.latest_frame is None
                or self.latest_frame[0] == last_sequence
            ):
                return None
            sequence, captured_at, frame = self.latest_frame
            return sequence, captured_at, frame.copy()

    def _video_timestamp_ms(self, captured_at, detector):
        value = int((captured_at - self.start_time) * 1000.0)
        return max(value, detector.last_timestamp_ms + 1)

    @staticmethod
    def _pose_head_roi(result, frame_shape, sequence, captured_at):
        if not face_cfg.POSE_HEAD_ROI_ENABLED or not result.pose_landmarks:
            return None
        height, width = frame_shape[:2]
        landmarks = result.pose_landmarks[0]
        if len(landmarks) < 13:
            return None
        head_indices = tuple(range(11))

        def valid(index):
            point = landmarks[index]
            return (
                point.visibility >= face_cfg.POSE_HEAD_VISIBILITY_MIN
                and point.presence >= face_cfg.POSE_HEAD_PRESENCE_MIN
                and np.isfinite((point.x, point.y)).all()
                and 0.0 <= point.x <= 1.0 and 0.0 <= point.y <= 1.0
            )

        valid_head = [index for index in head_indices if valid(index)]
        if len(valid_head) < face_cfg.POSE_HEAD_MIN_VALID_POINTS or 0 not in valid_head:
            return None
        points = np.asarray(
            [(landmarks[index].x * width, landmarks[index].y * height) for index in valid_head],
            dtype=float,
        )
        center = np.median(points, axis=0)
        span_x = float(np.ptp(points[:, 0])) if len(points) > 1 else 0.0
        span_y = float(np.ptp(points[:, 1])) if len(points) > 1 else 0.0
        shoulders_valid = valid(11) and valid(12)
        shoulder_width = 0.0
        if shoulders_valid:
            shoulder_width = float(np.linalg.norm(np.asarray(
                [(landmarks[11].x - landmarks[12].x) * width,
                 (landmarks[11].y - landmarks[12].y) * height]
            )))
        roi_width = max(
            face_cfg.POSE_HEAD_MIN_SIZE_PX,
            span_x * face_cfg.POSE_HEAD_FACE_SPAN_SCALE,
            span_y * face_cfg.POSE_HEAD_FACE_SPAN_SCALE,
            shoulder_width * face_cfg.POSE_HEAD_SHOULDER_SCALE,
        ) * face_cfg.POSE_HEAD_EXPANSION
        roi_height = max(
            roi_width * face_cfg.POSE_HEAD_HEIGHT_TO_WIDTH,
            span_y * face_cfg.POSE_HEAD_FACE_SPAN_SCALE,
        )
        center[1] += face_cfg.POSE_HEAD_CENTER_Y_OFFSET * roi_height
        x1 = max(0, int(round(center[0] - roi_width / 2)))
        y1 = max(0, int(round(center[1] - roi_height / 2)))
        x2 = min(width, int(round(center[0] + roi_width / 2)))
        y2 = min(height, int(round(center[1] + roi_height / 2)))
        if x2 - x1 < face_cfg.POSE_HEAD_MIN_SIZE_PX or y2 - y1 < face_cfg.POSE_HEAD_MIN_SIZE_PX:
            return None
        confidence = float(np.mean([
            min(landmarks[index].visibility, landmarks[index].presence)
            for index in valid_head
        ]))
        coverage = len(valid_head) / len(head_indices)
        reliability = float(np.clip(
            0.70 * confidence + 0.20 * coverage + 0.10 * float(shoulders_valid),
            0.0, 1.0,
        ))
        if reliability < face_cfg.POSE_HEAD_ROI_MIN_RELIABILITY:
            return None
        return {
            "source": "pose_head_roi",
            "sequence": int(sequence),
            "captured_at": float(captured_at),
            "bbox_pixels": [x1, y1, x2, y2],
            "bbox_normalized": [x1 / width, y1 / height, x2 / width, y2 / height],
            "original_frame_size": [width, height],
            "reliability": reliability,
            "valid_head_points": len(valid_head),
        }

    def _store_head_roi(self, sequence, roi):
        with self.head_roi_condition:
            self.head_roi_cache[int(sequence)] = roi
            while len(self.head_roi_cache) > face_cfg.POSE_HEAD_ROI_CACHE_SIZE:
                self.head_roi_cache.pop(min(self.head_roi_cache))
            self.head_roi_condition.notify_all()

    def _matching_head_roi(self, sequence):
        if not face_cfg.POSE_HEAD_ROI_ENABLED or self.pose_detector is None:
            return None
        deadline = time.perf_counter() + face_cfg.POSE_HEAD_ROI_WAIT_SECONDS
        with self.head_roi_condition:
            while sequence not in self.head_roi_cache and not self.stop_event.is_set():
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                self.head_roi_condition.wait(remaining)
            return copy.deepcopy(self.head_roi_cache.get(sequence))

    def _pose_loop(self):
        self._video_loop(
            "pose", cfg.POSE_TARGET_HZ, self.pose_detector,
            self.pose_analyzer, self.pose_rate,
        )

    def _face_loop(self):
        self._video_loop(
            "face", cfg.FACE_TARGET_HZ, self.face_detector,
            self.face_analyzer, self.face_rate,
        )

    def _video_loop(self, module, target_hz, detector, analyzer, rate_meter):
        last_sequence = -1
        next_time = time.perf_counter()
        interval = 1.0 / target_hz
        try:
            while not self.stop_event.is_set():
                delay = next_time - time.perf_counter()
                if delay > 0 and self.stop_event.wait(delay):
                    break
                item = self._get_latest_frame(last_sequence)
                if item is None:
                    continue
                sequence, captured_at, frame = item
                last_sequence = sequence
                timestamp_ms = self._video_timestamp_ms(captured_at, detector)
                detection_frame = frame
                roi = None
                if module == "face":
                    roi = self._matching_head_roi(sequence)
                    if roi is not None:
                        x1, y1, x2, y2 = roi["bbox_pixels"]
                        detection_frame = frame[y1:y2, x1:x2].copy()
                        roi["normalized_to_original"] = {
                            "offset_x": x1, "offset_y": y1,
                            "scale_x": x2 - x1, "scale_y": y2 - y1,
                        }
                inference_start = time.perf_counter()
                result, timestamp_ms = detector.detect(detection_frame, timestamp_ms)
                inference_ms = (time.perf_counter() - inference_start) * 1000.0
                with self.analysis_lock:
                    if module == "pose":
                        self._store_head_roi(
                            sequence,
                            self._pose_head_roi(result, frame.shape, sequence, captured_at),
                        )
                        converted = analyzer.update(result, timestamp_ms, frame.shape)
                        analysis = analyzer.analyze(converted)
                        visual = draw_pose(frame.copy(), result)
                    else:
                        converted = analyzer.update(result, timestamp_ms, detection_frame.shape)
                        analysis = analyzer.analyze(converted)
                        if roi is not None:
                            face_reliability = analysis["reliability"]["score"]
                            weight = face_cfg.POSE_HEAD_ROI_RELIABILITY_WEIGHT
                            combined_reliability = float(
                                (1.0 - weight) * face_reliability
                                + weight * roi["reliability"]
                            )
                            analysis["reliability"]["score"] = combined_reliability
                            analysis["reliability"]["reliable"] = bool(
                                analysis["reliability"]["reliable"]
                                and combined_reliability >= face_cfg.RELIABILITY_THRESHOLD
                            )
                        analysis["detection_input"] = roi or {
                            "source": "full_frame",
                            "sequence": int(sequence),
                            "captured_at": float(captured_at),
                            "original_frame_size": [frame.shape[1], frame.shape[0]],
                        }
                        visual = draw_face(detection_frame.copy(), converted)
                encoded_ok, encoded = cv2.imencode(
                    ".jpg", visual,
                    [cv2.IMWRITE_JPEG_QUALITY, cfg.JPEG_QUALITY],
                )
                generated_at = time.perf_counter()
                rate_meter.tick(generated_at)
                with self.lock:
                    self.records[module] = {
                        "analysis": self._json_safe(analysis),
                        "captured_at": float(captured_at),
                        "generated_at": float(generated_at),
                        "inference_ms": float(inference_ms),
                    }
                    if encoded_ok:
                        self.jpeg[module] = {
                            "data": encoded.tobytes(),
                            "captured_at": float(captured_at),
                            "version": self.jpeg[module]["version"] + 1,
                        }
                next_time += interval
                if next_time < time.perf_counter() - interval:
                    next_time = time.perf_counter()
        except Exception as error:
            self._record_error(module, error)

    def _audio_loop(self):
        waveform = np.empty(0, dtype=np.float32)
        waveform_interval = 1.0 / cfg.WAVEFORM_UPDATE_HZ
        try:
            while not self.stop_event.is_set():
                if self.media_source is None:
                    detection = self.audio_detector.read()
                else:
                    block = self.media_source.read_audio_block()
                    if block is None:
                        self.stop_event.wait(0.005)
                        continue
                    samples, start_seconds, _end_seconds = block
                    detection = self.audio_detector.process_external_block(
                        samples, self.media_source.timeline_origin + start_seconds
                    )
                frame = self.audio_analyzer.update(detection)
                analysis = self.audio_analyzer.analyze(frame)
                generated_at = time.perf_counter()
                samples = detection.get("samples")
                discontinuity = bool(detection.get("discontinuity"))
                if discontinuity:
                    waveform = np.empty(0, dtype=np.float32)
                if samples is not None:
                    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
                    waveform = np.concatenate((waveform, samples))[-self.waveform_limit:]

                update_waveform = self._waveform_update_due(
                    generated_at, discontinuity, waveform_interval
                )
                envelope = None
                if update_waveform:
                    envelope = self.compress_waveform_envelope(waveform)
                    waveform_duration = len(waveform) / audio_cfg.SAMPLE_RATE

                with self.lock:
                    if update_waveform:
                        self.waveform = waveform
                        self.compressed_waveform = envelope
                        self.waveform_duration = float(waveform_duration)
                        self.waveform_end_time = (
                            detection.get("block_end_time")
                            if len(waveform) else None
                        )
                        self.last_waveform_update = generated_at
                    self.records["audio"] = {
                        "analysis": self._json_safe(analysis),
                        "captured_at": detection.get("block_end_time"),
                        "generated_at": float(generated_at),
                        "inference_ms": self._json_safe(detection.get("inference_ms", {})),
                    }
        except Exception as error:
            self._record_error("audio", error)

    @staticmethod
    def compress_waveform(samples, max_points=cfg.WAVEFORM_POINTS):
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(samples) == 0:
            return []
        if len(samples) <= max_points:
            return [float(value) for value in samples]
        bins = max(1, max_points // 2)
        boundaries = np.linspace(0, len(samples), bins + 1, dtype=int)
        output = []
        for index in range(bins):
            segment = samples[boundaries[index]:boundaries[index + 1]]
            if len(segment):
                output.extend((float(np.min(segment)), float(np.max(segment))))
        return output[:max_points]

    @staticmethod
    def compress_waveform_envelope(samples, max_bins=cfg.WAVEFORM_POINTS // 2):
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(samples) == 0:
            return []
        bins = min(max(1, int(max_bins)), len(samples))
        boundaries = np.linspace(0, len(samples), bins + 1, dtype=int)
        envelope = []
        for index in range(bins):
            segment = samples[boundaries[index]:boundaries[index + 1]]
            if len(segment):
                envelope.append([
                    float(np.min(segment)),
                    float(np.max(segment)),
                ])
        return envelope

    def _waveform_update_due(self, now, discontinuity=False, interval=None):
        interval = interval or (1.0 / cfg.WAVEFORM_UPDATE_HZ)
        return bool(discontinuity or now - self.last_waveform_update >= interval)

    def _module_snapshot(self, module, now, ttl):
        record = self.records[module]
        if record is None:
            return {
                "available": False, "device_available": False,
                "data_fresh": False, "stale": True,
                "observation_age": None, "result_age": None,
                "processing_latency": None, "age_seconds": None,
                "target_detected": None, "observation_reliable": None,
                "observation_available": False,
                "captured_at": None, "generated_at": None,
                "inference_ms": None, "analysis": None,
            }
        captured_at = record.get("captured_at")
        generated_at = record.get("generated_at")
        observation_age = (
            max(0.0, now - captured_at) if captured_at is not None else None
        )
        result_age = (
            max(0.0, now - generated_at) if generated_at is not None else None
        )
        processing_latency = (
            max(0.0, generated_at - captured_at)
            if captured_at is not None and generated_at is not None else None
        )
        result_fresh = bool(result_age is not None and result_age <= ttl)
        fresh = bool(
            observation_age is not None
            and observation_age <= ttl
            and result_fresh
        )
        if self.source_spec["type"] == "image":
            result_fresh = fresh = True
        analysis = record["analysis"]
        data_available = not (
            module == "audio"
            and isinstance(analysis, dict)
            and not analysis.get("audio_available", False)
        )
        resource_available = {
            "pose": self.camera is not None and self.pose_detector is not None,
            "face": self.camera is not None and self.face_detector is not None,
            "audio": self.audio_detector is not None,
        }.get(module, False)
        related_errors = {module}
        if module in ("pose", "face"):
            related_errors.add("camera")
        device_available = bool(
            not related_errors.intersection(self.errors)
            and (resource_available or record is not None)
        )
        detected_key = {"pose": "person_detected", "face": "face_detected"}.get(module)
        target_detected = (
            bool(analysis.get(detected_key))
            if detected_key and isinstance(analysis, dict) and detected_key in analysis
            else None
        )
        reliability = analysis.get("reliability") if isinstance(analysis, dict) else None
        observation_reliable = (
            bool(reliability.get("reliable"))
            if isinstance(reliability, dict) and "reliable" in reliability else None
        )
        if module == "pose" and isinstance(analysis, dict):
            observation_reliable = (
                bool(
                    target_detected
                    and analysis.get("activity_scope") != "none"
                    and analysis.get("temporal_coverage", 0.0)
                    >= pose_cfg.MIN_TEMPORAL_COVERAGE
                )
                if target_detected is not None else None
            )
        available = bool(device_available and fresh and data_available)
        observation_available = bool(
            available
            and target_detected is not False
            and observation_reliable is not False
        )
        return {
            "available": available,
            "device_available": device_available,
            "data_fresh": fresh,
            "stale": not fresh,
            "age_seconds": observation_age,
            "observation_age": observation_age,
            "result_age": result_age,
            "processing_latency": processing_latency,
            "target_detected": target_detected,
            "observation_reliable": observation_reliable,
            "observation_available": observation_available,
            "captured_at": captured_at,
            "generated_at": generated_at,
            "inference_ms": record["inference_ms"],
            "analysis": (
                copy.deepcopy(analysis)
                if fresh or (module == "audio" and result_fresh) else None
            ),
        }

    def snapshot(self):
        now = time.perf_counter()
        with self.lock:
            pose = self._module_snapshot("pose", now, cfg.POSE_RESULT_TTL_SECONDS)
            face = self._module_snapshot("face", now, cfg.FACE_RESULT_TTL_SECONDS)
            audio = self._module_snapshot("audio", now, cfg.AUDIO_RESULT_TTL_SECONDS)
            waveform_values = copy.deepcopy(self.compressed_waveform)
            waveform_duration = self.waveform_duration
            waveform_age = (
                max(0.0, now - self.waveform_end_time)
                if self.waveform_end_time is not None else None
            )
            waveform_available = bool(
                waveform_values and waveform_age is not None
                and waveform_age <= cfg.AUDIO_RESULT_TTL_SECONDS
            )
            lighting = copy.deepcopy(self.lighting)
            history = copy.deepcopy(list(self.history))
            errors = copy.deepcopy(self.errors)
            status = self.status
            uptime = now - self.start_time if self.start_time is not None else 0.0
            performance = copy.deepcopy(self.performance)
            fusion = copy.deepcopy(self.fusion)
            source = self._source_snapshot()
            camera_device = (
                self.camera.status()
                if self.source_spec["type"] == "live"
                and self.camera is not None
                and hasattr(self.camera, "status")
                else None
            )
            microphone = getattr(self.audio_detector, "microphone", None)
            microphone_device = (
                microphone.status()
                if microphone is not None and hasattr(microphone, "status")
                else None
            )
        data = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "monotonic_time": float(now),
            "system": {
                "status": status,
                "uptime_seconds": float(max(0.0, uptime)),
                "errors": errors,
                "performance": performance,
                "devices": {
                    "camera": camera_device,
                    "microphone": microphone_device,
                },
            },
            "pose": pose,
            "face": face,
            "audio": audio,
            "waveform": {
                "available": waveform_available,
                "stale": not waveform_available,
                "age_seconds": waveform_age,
                "sample_rate": audio_cfg.SAMPLE_RATE,
                "duration_seconds": waveform_duration if waveform_available else 0.0,
                "configured_duration_seconds": cfg.WAVEFORM_SECONDS,
                "envelope": waveform_values if waveform_available else [],
            },
            "fusion": fusion,
            "source": source,
            "lighting": lighting,
            "history": history,
        }
        return self._json_safe(data)

    def get_jpeg(self, module):
        if module not in self.jpeg:
            raise ValueError("Unknown video module")
        now = time.perf_counter()
        with self.lock:
            item = self.jpeg[module]
            if self.source_spec["type"] != "image" and now - item["captured_at"] > cfg.VIDEO_FRAME_TTL_SECONDS:
                return self.placeholder_jpeg[module], item["version"]
            return item["data"], item["version"]

    def set_lighting_mode(self, mode):
        with self.lock:
            self.lighting_controller.set_mode(mode)
            self.lighting = self.lighting_controller.snapshot()
            result = copy.deepcopy(self.lighting)
        self.add_event("lighting_mode", f"lighting mode: {mode}", result["target_lux"])
        return result

    def set_manual_lux(self, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("lux must be numeric")
        with self.lock:
            self.lighting_controller.set_manual_lux(value)
            self.lighting = self.lighting_controller.snapshot()
            result = copy.deepcopy(self.lighting)
        self.add_event("lighting_manual", "manual illuminance adjusted", value)
        return result

    def lighting_snapshot(self):
        with self.lock:
            return copy.deepcopy(self.lighting)

    def _source_snapshot(self):
        if self.media_source is not None:
            snapshot = self.media_source.snapshot()
            snapshot["name"] = self.source_spec["name"]
            snapshot["revision"] = self.source_revision
            return snapshot
        return {"type": self.source_spec["type"], "name": self.source_spec["name"], "state": "playing" if self.running else "stopped", "position_seconds": None, "duration_seconds": None, "progress": None, "has_audio": self.source_spec["type"] == "live", "revision": self.source_revision}

    def playback_media_path(self, revision):
        """Return the current uploaded video only when the request is not stale."""
        with self.lock:
            source = self.media_source
            if source is None or source.kind != "video" or not source.has_audio:
                raise RuntimeError("current source has no playable video audio")
            if int(revision) != self.source_revision:
                raise RuntimeError("stale media source")
            path = source.path
        if not path.is_file():
            raise RuntimeError("media file is unavailable")
        return path

    def select_source(self, source_type, path=None, owned=False, display_name=None):
        if source_type not in ("live", "video", "image"):
            raise ValueError("source type must be live, video, or image")
        if source_type != "live" and not path:
            raise ValueError("media path is required")
        self.stop()
        self.source_revision += 1
        self.source_spec = {
            "type": source_type,
            "path": str(path) if path else None,
            "name": display_name or (Path(path).name if path else "Live camera and microphone"),
        }
        self.owned_media_path = Path(path).resolve() if path and owned else None
        self.records = {"pose": None, "face": None, "audio": None}
        self.latest_frame, self.frame_sequence = None, 0
        with self.head_roi_condition:
            self.head_roi_cache.clear()
        self.waveform, self.compressed_waveform = np.empty(0, dtype=np.float32), []
        self.fusion_analyzer.reset()
        self.last_semantic_alert_signature = None
        self.lighting_controller.reset_timebase()
        self.start()
        self.add_event("source", f"source switched: {self.source_spec['name']}")
        return self._source_snapshot()

    def control_source(self, action):
        if self.media_source is None:
            raise RuntimeError("playback controls require a media source")
        if action == "play" and (self.media_source.stopped or self.media_source.finished):
            action = "replay"
        if action == "play":
            self.media_source.play()
        elif action == "pause":
            self.media_source.pause()
        elif action == "replay":
            self.media_source.replay()
            self.fusion_analyzer.reset()
            self.last_semantic_alert_signature = None
            with self.analysis_lock:
                if self.pose_analyzer:
                    self.pose_analyzer.reset()
                if self.face_analyzer:
                    self.face_analyzer.reset()
            if self.audio_analyzer:
                self.audio_analyzer.reset()
            if self.audio_detector:
                self.audio_detector.reset()
            with self.lock:
                self.records = {"pose": None, "face": None, "audio": None}
                self.waveform, self.compressed_waveform = np.empty(0, dtype=np.float32), []
            with self.head_roi_condition:
                self.head_roi_cache.clear()
        elif action == "stop":
            self.media_source.stop()
        else:
            raise ValueError("unknown playback action")
        return self._source_snapshot()

    def stop(self):
        with self.lock:
            if not self.running and self.status == "stopped":
                return
            self.status = "stopping"
        self.stop_event.set()
        with self.frame_condition:
            self.frame_condition.notify_all()
        with self.head_roi_condition:
            self.head_roi_condition.notify_all()
        deadline = time.perf_counter() + cfg.THREAD_JOIN_TIMEOUT_SECONDS
        for thread in self.threads:
            thread.join(max(0.0, deadline - time.perf_counter()))
        alive_threads = [thread.name for thread in self.threads if thread.is_alive()]
        if alive_threads:
            message = "工作线程未在超时内退出：" + ", ".join(alive_threads)
            with self.lock:
                self.errors["shutdown"] = message
                self.status = "stop_timeout"
            self.add_event("system_error", message)
            return False
        for resource, method in (
            (self.pose_detector, "close"),
            (self.face_detector, "close"),
            (self.audio_detector, "close"),
            (self.camera, "release"),
        ):
            if resource is not None:
                try:
                    getattr(resource, method)()
                except Exception as error:
                    self._record_error("shutdown", error)
        self.threads = []
        self.camera = self.pose_detector = self.face_detector = None
        self.media_source = None
        self.audio_detector = None
        self.pose_analyzer = self.face_analyzer = self.audio_analyzer = None
        with self.lock:
            self.running = False
            self.status = "stopped"
        if self.owned_media_path is not None:
            self.owned_media_path.unlink(missing_ok=True)
            self.owned_media_path = None
        self.add_event("system", "统一感知系统已停止")
        return True
