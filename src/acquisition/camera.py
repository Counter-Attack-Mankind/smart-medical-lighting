"""Platform-aware OpenCV camera acquisition."""

import logging
import platform

import cv2

from config import system_config as cfg


LOGGER = logging.getLogger(__name__)


def _decode_fourcc(value):
    value = int(value)
    return "".join(
        chr((value >> (8 * index)) & 0xFF) for index in range(4)
    ).rstrip("\x00")


def _capture_backend():
    system = platform.system()
    backend_name = (
        cfg.CAMERA_BACKEND_WINDOWS if system == "Windows"
        else cfg.CAMERA_BACKEND_LINUX if system == "Linux"
        else None
    )
    return (
        getattr(cv2, f"CAP_{backend_name}", cv2.CAP_ANY)
        if backend_name else cv2.CAP_ANY
    )


class Camera:
    def __init__(
        self,
        camera_id=cfg.CAMERA_ID,
        width=cfg.CAMERA_WIDTH,
        height=cfg.CAMERA_HEIGHT,
        target_fps=cfg.CAMERA_TARGET_HZ,
        codec=cfg.CAMERA_CODEC,
        device_name=cfg.CAMERA_NAME,
        backend=None,
    ):
        self.camera_id = camera_id
        self.device_name = device_name
        self.backend = _capture_backend() if backend is None else backend
        self.cap = cv2.VideoCapture(camera_id, self.backend)

        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(
                f"无法打开摄像头 {device_name}（索引 {camera_id}）"
            )

        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, target_fps)

        # C920e/DirectShow requires MJPG to be applied again after resolution
        # and FPS, otherwise the driver can silently fall back to YUY2/5 FPS.
        self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)

        self.actual_width = int(round(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        self.actual_height = int(round(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.reported_fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.actual_codec = _decode_fourcc(
            self.cap.get(cv2.CAP_PROP_FOURCC)
        )
        try:
            self.backend_name = self.cap.getBackendName()
        except (AttributeError, cv2.error):
            self.backend_name = str(self.backend)

        if self.actual_codec.upper().startswith("YUY2"):
            LOGGER.warning(
                "摄像头实际编码仍为 YUY2；驱动报告的 %.2f FPS 只是配置值，"
                "不能视为实际采集帧率。请检查 MJPG 支持和 USB 连接。",
                self.reported_fps,
            )
        LOGGER.info(
            "摄像头已连接：%s（索引 %s，%s，%dx%d，%s，"
            "驱动报告 %.2f FPS）",
            self.device_name,
            self.camera_id,
            self.backend_name,
            self.actual_width,
            self.actual_height,
            self.actual_codec,
            self.reported_fps,
        )

    def read(self):
        success, frame = self.cap.read()
        if not success:
            raise RuntimeError("摄像头读取画面失败")
        return frame

    def release(self):
        self.cap.release()

    def status(self):
        return {
            "connected": bool(self.cap.isOpened()),
            "name": self.device_name,
            "index": int(self.camera_id),
            "backend": self.backend_name,
            "width": int(self.actual_width),
            "height": int(self.actual_height),
            "codec": self.actual_codec,
            # CAP_PROP_FPS is driver-reported; the runtime measures capture FPS.
            "configured_fps": float(self.reported_fps),
        }


if __name__ == "__main__":
    camera = None
    try:
        camera = Camera()
        while True:
            frame = camera.read()
            cv2.imshow("Camera Test", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except RuntimeError as error:
        print(f"[ERROR] {error}")
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
