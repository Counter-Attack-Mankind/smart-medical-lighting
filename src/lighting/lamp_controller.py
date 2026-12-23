"""Thread-safe TinyTuya controller for the local smart lamp."""

from __future__ import annotations

import copy
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tinytuya


BASE_DIR = Path(__file__).resolve().parent
DEVICES_FILE = BASE_DIR.parents[1] / "private/devices.json"

DEVICE_IP = "192.168.1.12"
DEVICE_PORT = 6668
PROTOCOL_VERSION = 3.5

# Keep every hardware-dependent value here so later physical verification only
# requires changing this section.
DP_POWER = "20"
DP_MODE = "21"
DP_BRIGHTNESS = "22"
DP_TEMPERATURE = "23"
WHITE_MODE = "white"

BRIGHTNESS_PERCENT_MIN = 1
BRIGHTNESS_PERCENT_MAX = 100
BRIGHTNESS_DP_MIN = 10
BRIGHTNESS_DP_MAX = 1000
BRIGHTNESS_DP_PER_PERCENT = 10

TEMPERATURE_PERCENT_MIN = 0
TEMPERATURE_PERCENT_MAX = 100
TEMPERATURE_DP_MIN = 0
TEMPERATURE_DP_MAX = 1000
TEMPERATURE_DP_PER_PERCENT = 10
TEMPERATURE_WARM_AT_PERCENT = 0
TEMPERATURE_COOL_AT_PERCENT = 100

SOCKET_TIMEOUT_SECONDS = 3
SOCKET_RETRY_LIMIT = 1
SOCKET_RETRY_DELAY_SECONDS = 0.2


class LampConfigurationError(RuntimeError):
    """Raised when the local device record cannot be loaded safely."""


class LampCommunicationError(RuntimeError):
    """Raised when TinyTuya reports a device communication failure."""


class LampController:
    """Own the TinyTuya device and serialize every socket operation."""

    def __init__(self, devices_file: Path = DEVICES_FILE) -> None:
        device_config = self._load_device_config(devices_file)
        self._lock = threading.Lock()
        self._secret_values = (str(device_config["key"]),)
        self._last_successful_status: dict[str, Any] | None = None
        self._last_success_at: str | None = None

        self._lamp = tinytuya.Device(
            dev_id=device_config["id"],
            address=DEVICE_IP,
            local_key=device_config["key"],
        )
        self._lamp.set_version(PROTOCOL_VERSION)
        self._lamp.set_socketTimeout(SOCKET_TIMEOUT_SECONDS)
        self._lamp.set_socketRetryLimit(SOCKET_RETRY_LIMIT)
        self._lamp.set_socketRetryDelay(SOCKET_RETRY_DELAY_SECONDS)

    @staticmethod
    def _load_device_config(devices_file: Path) -> dict[str, Any]:
        try:
            devices = json.loads(devices_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LampConfigurationError(
                f"无法读取设备配置文件 {devices_file.name}"
            ) from exc

        device = next(
            (item for item in devices if item.get("id")), None
        )
        if not device or not device.get("key"):
            raise LampConfigurationError("devices.json 中未找到目标设备或 Local Key")
        return device

    @staticmethod
    def _check_tinytuya_response(response: Any, operation: str) -> None:
        if isinstance(response, dict) and "Error" in response:
            error_message = str(response.get("Error") or "未知通信错误")
            error_code = response.get("Err")
            suffix = f"（错误码 {error_code}）" if error_code is not None else ""
            raise LampCommunicationError(f"{operation}失败：{error_message}{suffix}")
        if response is None:
            raise LampCommunicationError(f"{operation}失败：设备未返回数据")

    @staticmethod
    def _normalize_status(response: Any) -> dict[str, Any]:
        LampController._check_tinytuya_response(response, "读取状态")
        if not isinstance(response, dict) or not isinstance(response.get("dps"), dict):
            raise LampCommunicationError("读取状态失败：设备返回格式异常")
        return response

    def _read_status_locked(self) -> dict[str, Any]:
        status = self._normalize_status(self._lamp.status())
        self._last_successful_status = copy.deepcopy(status)
        self._last_success_at = datetime.now(timezone.utc).isoformat()
        return status

    def get_status(self) -> dict[str, Any]:
        """Read the device; on failure preserve and return the last good data."""
        with self._lock:
            try:
                status = self._read_status_locked()
                return self._status_payload(
                    connected=True,
                    realtime=True,
                    status=status,
                    error=None,
                )
            except (LampCommunicationError, OSError) as exc:
                return self._status_payload(
                    connected=False,
                    realtime=False,
                    status=self._last_successful_status,
                    error=self._safe_error(exc),
                )
            except Exception as exc:  # TinyTuya may surface socket errors directly.
                return self._status_payload(
                    connected=False,
                    realtime=False,
                    status=self._last_successful_status,
                    error=self._safe_error(exc),
                )

    def set_power(self, power: bool) -> dict[str, Any]:
        with self._lock:
            try:
                response = self._lamp.set_value(int(DP_POWER), power)
                self._check_tinytuya_response(response, "电源控制")
                return self._successful_control_payload(self._read_status_locked())
            except LampCommunicationError:
                raise
            except Exception as exc:
                raise LampCommunicationError(
                    f"电源控制失败：{self._safe_error(exc)}"
                ) from exc

    def send_white(self, brightness=None, temperature=None):
        """Write once. Only get_status() publishes measured DP values."""
        payload = {}
        if brightness is not None:
            if not BRIGHTNESS_PERCENT_MIN <= brightness <= BRIGHTNESS_PERCENT_MAX:
                raise ValueError("invalid brightness")
            payload[DP_BRIGHTNESS] = brightness * BRIGHTNESS_DP_PER_PERCENT
        if temperature is not None:
            if not TEMPERATURE_PERCENT_MIN <= temperature <= TEMPERATURE_PERCENT_MAX:
                raise ValueError("invalid temperature")
            payload[DP_TEMPERATURE] = temperature * TEMPERATURE_DP_PER_PERCENT
        with self._lock:
            # Avoid writing white mode on every step. A single-DP device
            # must not receive a second setting inside the fallback command.
            if self._parse_dps(self._last_successful_status)["mode"] != WHITE_MODE:
                payload[DP_MODE] = WHITE_MODE
            retry = getattr(self._lamp, "set_sendRetryLimit", None)
            original = getattr(self._lamp, "sendRetryLimit", None)
            if retry:
                retry(0)
            try:
                response = self._lamp.set_multiple_values(payload)
                self._check_tinytuya_response(response, "渐变控制")
            finally:
                if retry:
                    retry(original)

    def set_brightness(self, percentage: int) -> dict[str, Any]:
        if not BRIGHTNESS_PERCENT_MIN <= percentage <= BRIGHTNESS_PERCENT_MAX:
            raise ValueError("亮度百分比必须在 1–100 之间")
        dp_value = percentage * BRIGHTNESS_DP_PER_PERCENT

        with self._lock:
            try:
                response = self._lamp.set_multiple_values(
                    {
                        DP_POWER: True,
                        DP_MODE: WHITE_MODE,
                        DP_BRIGHTNESS: dp_value,
                    }
                )
                self._check_tinytuya_response(response, "亮度控制")
                return self._successful_control_payload(self._read_status_locked())
            except LampCommunicationError:
                raise
            except Exception as exc:
                raise LampCommunicationError(
                    f"亮度控制失败：{self._safe_error(exc)}"
                ) from exc

    def set_temperature(self, percentage: int) -> dict[str, Any]:
        if not TEMPERATURE_PERCENT_MIN <= percentage <= TEMPERATURE_PERCENT_MAX:
            raise ValueError("相对色温百分比必须在 0–100 之间")
        dp_value = percentage * TEMPERATURE_DP_PER_PERCENT

        with self._lock:
            try:
                response = self._lamp.set_multiple_values(
                    {
                        DP_POWER: True,
                        DP_MODE: WHITE_MODE,
                        DP_TEMPERATURE: dp_value,
                    }
                )
                self._check_tinytuya_response(response, "相对色温控制")
                return self._successful_control_payload(self._read_status_locked())
            except LampCommunicationError:
                raise
            except Exception as exc:
                raise LampCommunicationError(
                    f"相对色温控制失败：{self._safe_error(exc)}"
                ) from exc

    def _safe_error(self, exc: BaseException) -> str:
        # Do not expose object reprs or configuration data in API messages.
        message = str(exc).strip()
        message = message if message else exc.__class__.__name__
        for secret in self._secret_values:
            if secret:
                message = message.replace(secret, "[已隐藏]")
        return message

    def _successful_control_payload(self, status: dict[str, Any]) -> dict[str, Any]:
        return {
            "success": True,
            **self._status_payload(True, True, status, None),
        }

    def _status_payload(
        self,
        connected: bool,
        realtime: bool,
        status: dict[str, Any] | None,
        error: str | None,
    ) -> dict[str, Any]:
        return {
            "connected": connected,
            "realtime": realtime,
            "last_success_at": self._last_success_at,
            "error": error,
            "dps": self._parse_dps(status),
            "raw_status": copy.deepcopy(status),
        }

    @staticmethod
    def _parse_dps(status: dict[str, Any] | None) -> dict[str, Any]:
        dps = status.get("dps", {}) if status else {}
        brightness_dp = dps.get(DP_BRIGHTNESS)
        temperature_dp = dps.get(DP_TEMPERATURE)
        return {
            "power": dps.get(DP_POWER),
            "mode": dps.get(DP_MODE),
            "brightness_dp": brightness_dp,
            "brightness_percent": LampController._dp_to_percent(
                brightness_dp, BRIGHTNESS_DP_PER_PERCENT
            ),
            "temperature_dp": temperature_dp,
            "temperature_percent": LampController._dp_to_percent(
                temperature_dp, TEMPERATURE_DP_PER_PERCENT
            ),
        }

    @staticmethod
    def _dp_to_percent(value: Any, scale: int) -> int | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return round(value / scale)

    def close(self):
        self._lamp.close()
