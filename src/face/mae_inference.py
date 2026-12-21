"""Strict MAE-DFER model loading and latest-window-only CUDA inference."""

from dataclasses import dataclass
import time

import numpy as np
import torch

from config import live_config as cfg
from .model_factory import (
    MAFW_CLASSES,
    build_model,
    default_inference_args,
)


CLASS_NAMES = (
    "anger",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
    "contempt",
    "anxiety",
    "helplessness",
    "disappointment",
)


@dataclass(frozen=True)
class InferenceResult:
    generation: int
    probabilities: tuple
    top_indices: tuple
    latency_ms: float
    completed_at: float
    window_span_seconds: float
    allocated_vram_mb: float
    reserved_vram_mb: float


class MaeDferInference:
    def __init__(
        self,
        checkpoint=cfg.CHECKPOINT,
        device_name=cfg.CUDA_DEVICE,
    ):
        if tuple(MAFW_CLASSES) != CLASS_NAMES:
            raise RuntimeError("MAFW class order does not match the validated label order.")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this live FP32 test.")
        self.device = torch.device(device_name)
        self.device_label = f"{self.device}: {torch.cuda.get_device_name(self.device)}"

        args = default_inference_args()
        args.nb_classes = len(CLASS_NAMES)
        args.class_names = CLASS_NAMES
        self.model = build_model(args)

        checkpoint = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
        if not isinstance(state_dict, dict):
            raise ValueError("Unsupported MAE-DFER checkpoint format.")

        clean_state = {}
        for key, value in state_dict.items():
            for prefix in ("module.", "backbone.", "encoder."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            clean_state[key] = value
        if tuple(clean_state["head.weight"].shape) != (11, 512):
            raise RuntimeError("Checkpoint classification head is not MAFW 11-class.")
        if tuple(clean_state["head.bias"].shape) != (11,):
            raise RuntimeError("Checkpoint classification bias is not MAFW 11-class.")
        self.model.load_state_dict(clean_state, strict=True)
        del checkpoint, state_dict, clean_state

        self.model = self.model.to(self.device, dtype=torch.float32).eval()
        self.parameter_count = sum(parameter.numel() for parameter in self.model.parameters())
        self.mean = torch.tensor(
            cfg.MODEL_MEAN,
            dtype=torch.float32,
            device=self.device,
        ).view(3, 1, 1, 1)
        self.std = torch.tensor(
            cfg.MODEL_STD,
            dtype=torch.float32,
            device=self.device,
        ).view(3, 1, 1, 1)

        # One-time CUDA allocation/warm-up; all live calls remain FP32.
        warmup = torch.zeros(
            (1, 3, cfg.WINDOW_FRAMES, cfg.FACE_INPUT_SIZE, cfg.FACE_INPUT_SIZE),
            dtype=torch.float32,
            device=self.device,
        )
        with torch.inference_mode():
            output = self.model(warmup)
        torch.cuda.synchronize(self.device)
        if tuple(output.shape) != (1, len(CLASS_NAMES)):
            raise RuntimeError(f"Unexpected model output shape: {tuple(output.shape)}")
        del warmup, output

    def predict(self, frames_rgb, generation, window_span_seconds):
        frames_rgb = np.asarray(frames_rgb)
        expected_shape = (
            cfg.WINDOW_FRAMES,
            cfg.FACE_INPUT_SIZE,
            cfg.FACE_INPUT_SIZE,
            3,
        )
        if frames_rgb.shape != expected_shape:
            raise ValueError(
                f"Expected RGB window {expected_shape}, got {frames_rgb.shape}."
            )
        tensor = torch.from_numpy(np.ascontiguousarray(frames_rgb))
        tensor = tensor.permute(3, 0, 1, 2).to(
            self.device,
            dtype=torch.float32,
            non_blocking=True,
        )
        tensor.div_(255.0).sub_(self.mean).div_(self.std)
        tensor = tensor.unsqueeze(0)

        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits.float(), dim=-1)
        torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - started) * 1000.0

        if tuple(logits.shape) != (1, len(CLASS_NAMES)):
            raise RuntimeError(f"Unexpected model output shape: {tuple(logits.shape)}")
        if not torch.isfinite(probabilities).all():
            raise RuntimeError("Model produced non-finite probabilities.")
        scores = probabilities[0].detach().cpu().tolist()
        top_indices = tuple(
            int(index) for index in torch.topk(probabilities[0], k=3).indices.cpu().tolist()
        )
        return InferenceResult(
            generation=int(generation),
            probabilities=tuple(float(score) for score in scores),
            top_indices=top_indices,
            latency_ms=float(latency_ms),
            completed_at=time.perf_counter(),
            window_span_seconds=float(window_span_seconds),
            allocated_vram_mb=float(torch.cuda.memory_allocated(self.device) / 1024**2),
            reserved_vram_mb=float(torch.cuda.memory_reserved(self.device) / 1024**2),
        )
