"""MediaPipe VIDEO-mode face detection and square, optionally aligned ROI extraction."""

from dataclasses import dataclass
import math

import cv2
import mediapipe as mp
import numpy as np

from config import live_config as cfg
from .face_analyzer import FaceAnalyzer


LEFT_EYE_INDICES = (33, 133, 159, 145)
RIGHT_EYE_INDICES = (362, 263, 386, 374)


@dataclass(frozen=True)
class FaceObservation:
    valid: bool
    timestamp_ms: int
    bbox: tuple | None = None
    roi_rgb: np.ndarray | None = None
    aligned: bool = False
    alignment_degrees: float = 0.0
    preview: np.ndarray | None = None
    head: tuple | None = None


class FaceRoiExtractor:
    def __init__(
        self,
        model_path=cfg.FACE_LANDMARKER_MODEL,
        align=cfg.FACE_ALIGN_ENABLED,
        expansion=cfg.FACE_ROI_EXPANSION,
        output_size=cfg.FACE_INPUT_SIZE,
    ):
        model_path = str(model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=cfg.FACE_DETECTION_CONFIDENCE,
            min_face_presence_confidence=cfg.FACE_PRESENCE_CONFIDENCE,
            min_tracking_confidence=cfg.FACE_TRACKING_CONFIDENCE,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self.align = bool(align)
        self.expansion = float(expansion)
        self.output_size = int(output_size)
        self.last_timestamp_ms = -1
        self.previous = None
        self.generation = 0
        self.pending = None

    def detect(self, frame_bgr, captured_at):
        timestamp_ms = max(
            self.last_timestamp_ms + 1,
            int(round(float(captured_at) * 1000.0)),
        )
        self.last_timestamp_ms = timestamp_ms
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return FaceObservation(valid=False, timestamp_ms=timestamp_ms)

        landmarks = result.face_landmarks[0]
        height, width = frame_bgr.shape[:2]
        points = np.array(
            [(landmark.x * width, landmark.y * height) for landmark in landmarks],
            dtype=np.float32,
        )
        if not np.isfinite(points).all():
            return FaceObservation(valid=False, timestamp_ms=timestamp_ms)

        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        center = (minimum + maximum) * 0.5
        side = max(float(maximum[0] - minimum[0]), float(maximum[1] - minimum[1]))
        invalid = FaceObservation(False, timestamp_ms)
        visible = ((points >= 0) & (points < [width, height])).all(1)
        if side < cfg.MIN_FACE_SIDE or visible.mean() < cfg.MIN_VISIBLE or not visible[1]:
            return invalid
        side = min(side*self.expansion, width, height)
        eyes = np.array([points[list(ids)].mean(0) for ids in (LEFT_EYE_INDICES, RIGHT_EYE_INDICES)])
        eyes = eyes[eyes[:, 0].argsort()]
        dx, dy = eyes[1]-eyes[0]
        angle = math.degrees(math.atan2(dy, dx)) if self.align else 0.
        if dx < cfg.MIN_EYE_SPAN*side or abs(angle) > cfg.MAX_ROLL:
            return invalid
        eye = eyes.mean(0)
        offset = (eye-center)/side
        switch = False
        if self.previous is not None:
            old, size, last, roll, ref = self.previous
            dt = captured_at-last
            shift = np.linalg.norm(center-old)/size
            extent = np.maximum(0, np.minimum(np.minimum(size, side), (size+side)/2-abs(center-old)))
            inter = float(extent.prod())
            iou = inter/(size**2+side**2-inter)
            if not 0 < dt <= cfg.MAX_FACE_GAP:
                switch = True
            elif (iou < cfg.MIN_IOU or shift > cfg.MAX_SHIFT or max(size/side, side/size) > cfg.SWITCH_SCALE
                  or np.linalg.norm(offset-ref) > cfg.MAX_EYE_SHIFT or abs(angle-roll) > cfg.MAX_ROLL_CHANGE):
                pending = self.pending
                self.pending = center, side, angle, captured_at
                if (pending is None or captured_at-pending[3] > cfg.SHORT_LOST
                        or np.linalg.norm(center-pending[0]) > cfg.RELOCK_TOLERANCE*side
                        or abs(side-pending[1]) > cfg.RELOCK_TOLERANCE*side or abs(angle-pending[2]) > cfg.RELOCK_ROLL):
                    return invalid
                switch = True
            else:
                gain = min(1., max(cfg.ROI_GAIN, 3*shift, 2*abs(side/size-1)))
                center = old + gain*(center-old)
                side = size + gain*(side-size)
                angle = roll + cfg.ANGLE_GAIN*(angle-roll)
        n = min(round(side), width, height)
        x, y = np.clip(np.rint(center-n/2), 0, [width-n, height-n]).astype(int)
        # Positive OpenCV roll removes a downward slope in image coordinates.
        scale = self.output_size/n
        pivot = (float(x+n/2), float(y+n/2))
        matrix = cv2.getRotationMatrix2D(pivot, angle, scale)
        matrix[:, 2] += self.output_size/2-np.array(pivot)
        def rectangle(w, h):
            return np.float32([[0,0], [w,0], [w,h], [0,h]])
        footprint = cv2.transform(rectangle(self.output_size,self.output_size)[None],
                                  cv2.invertAffineTransform(matrix))[0]
        area, _ = cv2.intersectConvexConvex(footprint, rectangle(width,height))
        if area < n*n*(1-cfg.MAX_PADDING):
            return invalid
        projected = cv2.transform(points[None], matrix)[0]
        inside = ((projected >= 0) & (projected < self.output_size)).all(1)
        if inside.mean() < cfg.MIN_VISIBLE:
            return invalid
        rgb = cv2.warpAffine(frame_rgb, matrix, (self.output_size,)*2, borderMode=cv2.BORDER_REPLICATE)
        preview = cv2.resize(frame_bgr[y:y+n, x:x+n], (min(n,cfg.DISPLAY_SIZE),)*2, interpolation=cv2.INTER_AREA)
        self.previous = center, side, captured_at, angle, offset
        self.pending = None
        self.generation += int(switch)
        matrices = getattr(result, "facial_transformation_matrixes", None)
        head = None
        if matrices is not None and len(matrices):
            matrix = np.asarray(matrices[0])
            if matrix.shape == (4,4) and np.isfinite(matrix).all():
                angles = FaceAnalyzer.matrix_to_euler(matrix)
                if angles:
                    head = (angles["pitch"], angles["yaw"], *points[1])
        return FaceObservation(True, timestamp_ms, (x,y,x+n,y+n), rgb, self.align, angle, preview, head)

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
