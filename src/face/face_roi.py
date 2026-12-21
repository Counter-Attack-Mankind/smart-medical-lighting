"""MediaPipe VIDEO-mode face detection and square, optionally aligned ROI extraction."""

from dataclasses import dataclass
import math

import cv2
import mediapipe as mp
import numpy as np

from config import live_config as cfg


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
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self.align = bool(align)
        self.expansion = float(expansion)
        self.output_size = int(output_size)
        self.last_timestamp_ms = -1
        self.previous = None
        self.generation = 0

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
        side = max(2.0, side * self.expansion)
        if self.previous is not None:
            old, size, last = self.previous
            if (captured_at-last > cfg.MAX_FACE_GAP or np.linalg.norm(center-old) > size*.55
                    or max(size/side, side/size) > 1.65):
                self.generation += 1
            else:
                center = old + cfg.ROI_GAIN*(center-old)
                side = size + cfg.ROI_GAIN*(side-size)
        self.previous = center, side, captured_at
        x1 = int(math.floor(center[0] - side * 0.5))
        y1 = int(math.floor(center[1] - side * 0.5))
        size = max(2, int(math.ceil(side)))
        x2, y2 = x1 + size, y1 + size

        square = self._crop_with_padding(frame_rgb, x1, y1, x2, y2)
        if square is None:
            return FaceObservation(valid=False, timestamp_ms=timestamp_ms)

        angle = 0.0
        aligned = False
        if self.align:
            left_eye = points[list(LEFT_EYE_INDICES)].mean(axis=0)
            right_eye = points[list(RIGHT_EYE_INDICES)].mean(axis=0)
            if left_eye[0] > right_eye[0]:
                left_eye, right_eye = right_eye, left_eye
            delta = right_eye - left_eye
            if float(np.linalg.norm(delta)) > 2.0:
                angle = math.degrees(math.atan2(float(delta[1]), float(delta[0])))
                eye_center = (
                    float((left_eye[0] + right_eye[0]) * 0.5 - x1),
                    float((left_eye[1] + right_eye[1]) * 0.5 - y1),
                )
                matrix = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
                square = cv2.warpAffine(
                    square,
                    matrix,
                    (square.shape[1], square.shape[0]),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                aligned = True

        interpolation = (
            cv2.INTER_AREA
            if square.shape[0] >= self.output_size
            else cv2.INTER_CUBIC
        )
        roi_rgb = cv2.resize(
            square,
            (self.output_size, self.output_size),
            interpolation=interpolation,
        )
        display_bbox = (
            max(0, x1),
            max(0, y1),
            min(width - 1, x2),
            min(height - 1, y2),
        )
        return FaceObservation(
            valid=True,
            timestamp_ms=timestamp_ms,
            bbox=display_bbox,
            roi_rgb=np.ascontiguousarray(roi_rgb),
            aligned=aligned,
            alignment_degrees=float(angle),
        )

    @staticmethod
    def _crop_with_padding(image, x1, y1, x2, y2):
        height, width = image.shape[:2]
        source_x1, source_y1 = max(0, x1), max(0, y1)
        source_x2, source_y2 = min(width, x2), min(height, y2)
        if source_x2 <= source_x1 or source_y2 <= source_y1:
            return None
        crop = image[source_y1:source_y2, source_x1:source_x2]
        pad_left = source_x1 - x1
        pad_top = source_y1 - y1
        pad_right = x2 - source_x2
        pad_bottom = y2 - source_y2
        return cv2.copyMakeBorder(
            crop,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_REFLECT_101,
        )

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
