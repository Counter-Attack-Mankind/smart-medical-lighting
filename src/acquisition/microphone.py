"""Named microphone selection and bounded 16 kHz mono acquisition."""

import logging
import time
from queue import Empty, Full, Queue

import numpy as np
import sounddevice as sd

from config import audio_config as cfg


LOGGER = logging.getLogger(__name__)


class _StreamingLinearResampler:
    """Small stateful resampler used only when the device cannot open at 16 kHz."""

    def __init__(self, input_rate, output_rate):
        self.input_rate = float(input_rate)
        self.output_rate = float(output_rate)
        self.step = self.input_rate / self.output_rate
        self.input_count = 0
        self.output_count = 0
        self.next_position = 0.0
        self.previous_sample = None

    def process(self, samples):
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(samples) == 0:
            return np.empty(0, dtype=np.float32), self.output_count

        start = self.input_count
        if self.previous_sample is None:
            positions = np.arange(start, start + len(samples), dtype=np.float64)
            values = samples
        else:
            positions = np.arange(start - 1, start + len(samples), dtype=np.float64)
            values = np.concatenate((self.previous_sample[None], samples))

        last_position = float(start + len(samples) - 1)
        output_start = self.output_count
        if self.next_position > last_position:
            output = np.empty(0, dtype=np.float32)
        else:
            count = int(
                np.floor((last_position - self.next_position) / self.step)
            ) + 1
            targets = self.next_position + self.step * np.arange(count)
            output = np.interp(targets, positions, values).astype(np.float32)
            self.next_position += self.step * count
            self.output_count += count

        self.input_count += len(samples)
        self.previous_sample = samples[-1]
        return output, output_start


def _host_api_name(device, host_apis):
    index = int(device.get("hostapi", -1))
    if 0 <= index < len(host_apis):
        return str(host_apis[index].get("name", ""))
    return ""


def find_input_device(
    configured_device=cfg.MICROPHONE_DEVICE,
    name_keywords=cfg.MICROPHONE_NAME_KEYWORDS,
    preferred_host_api=cfg.MICROPHONE_HOST_API,
):
    """Return an input device index without falling back to an unrelated mic."""
    devices = list(sd.query_devices())
    host_apis = list(sd.query_hostapis())

    if configured_device is not None:
        info = sd.query_devices(configured_device, "input")
        if int(info["max_input_channels"]) < 1:
            raise RuntimeError(
                f"配置的音频设备没有输入通道：{configured_device}"
            )
        if isinstance(configured_device, (int, np.integer)):
            return int(configured_device)
        matches = [
            index for index, device in enumerate(devices)
            if device.get("name") == info.get("name")
            and int(device.get("max_input_channels", 0)) > 0
        ]
        if matches:
            return matches[0]
        raise RuntimeError(f"无法定位配置的音频输入设备：{configured_device}")

    keywords = tuple(str(value).lower() for value in name_keywords)
    candidates = [
        (index, device, _host_api_name(device, host_apis))
        for index, device in enumerate(devices)
        if int(device.get("max_input_channels", 0)) > 0
        and any(keyword in str(device.get("name", "")).lower() for keyword in keywords)
    ]
    if not candidates:
        expected = " / ".join(name_keywords)
        raise RuntimeError(
            f"未检测到名称包含 {expected} 的麦克风；不会自动切换到内置麦克风。"
        )

    preferred = str(preferred_host_api or "").lower()
    if preferred:
        for index, _device, host_api in candidates:
            if preferred in host_api.lower():
                return index
    return candidates[0][0]


class Microphone:
    def __init__(
        self,
        device=cfg.MICROPHONE_DEVICE,
        sample_rate=cfg.SAMPLE_RATE,
        block_size=cfg.BLOCK_SIZE,
        queue_size=cfg.MICROPHONE_QUEUE_SIZE,
    ):
        self.device = find_input_device(configured_device=device)
        self.sample_rate = int(sample_rate)
        self.block_size = int(block_size)
        self.buffer = Queue(maxsize=queue_size)
        self.dropped_blocks = 0
        self.input_overflows = 0
        self._released = False
        self._pending = np.empty(0, dtype=np.float32)
        self._stream_start_time = None
        self._emitted_samples = 0

        self.device_info = dict(sd.query_devices(self.device, "input"))
        host_apis = list(sd.query_hostapis())
        self.host_api = _host_api_name(self.device_info, host_apis)
        self.stream = None
        open_failures = []
        for capture_rate, capture_channels in self._compatible_formats():
            candidate_stream = None
            try:
                self._pending = np.empty(0, dtype=np.float32)
                self._stream_start_time = None
                self._emitted_samples = 0
                self.capture_sample_rate = capture_rate
                self.capture_channels = capture_channels
                self._resampler = _StreamingLinearResampler(
                    capture_rate, self.sample_rate
                )
                capture_block_size = max(1, int(round(
                    self.block_size * capture_rate / self.sample_rate
                )))
                candidate_stream = sd.InputStream(
                    device=self.device,
                    samplerate=capture_rate,
                    channels=capture_channels,
                    dtype="float32",
                    blocksize=capture_block_size,
                    callback=self._callback,
                )
                candidate_stream.start()
                self.stream = candidate_stream
                self.capture_sample_rate = capture_rate
                self.capture_channels = capture_channels
                break
            except Exception as error:
                open_failures.append(
                    f"{capture_rate} Hz/{capture_channels} ch: {error}"
                )
                if candidate_stream is not None:
                    try:
                        candidate_stream.close()
                    except Exception:
                        pass
        if self.stream is None:
            raise RuntimeError(
                f"无法打开麦克风 {self.device_info['name']}："
                + "; ".join(open_failures)
            )

        self.resampling = self.capture_sample_rate != self.sample_rate
        LOGGER.info(
            "麦克风已连接：%s（索引 %d，%s，采集 %d Hz/%d 声道，"
            "模型输入 %d Hz/单声道%s）",
            self.device_info["name"], self.device, self.host_api,
            self.capture_sample_rate, self.capture_channels, self.sample_rate,
            "，已启用重采样" if self.resampling else "",
        )

    def _compatible_formats(self):
        default_rate = int(round(float(self.device_info["default_samplerate"])))
        rates = [self.sample_rate]
        if default_rate not in rates:
            rates.append(default_rate)
        max_channels = int(self.device_info["max_input_channels"])
        channels = [1]
        if max_channels > 1:
            channels.append(min(max_channels, 2))

        compatible = []
        failures = []
        for rate in rates:
            for channel_count in channels:
                try:
                    sd.check_input_settings(
                        device=self.device,
                        channels=channel_count,
                        dtype="float32",
                        samplerate=rate,
                    )
                    compatible.append((int(rate), int(channel_count)))
                except Exception as error:
                    failures.append(f"{rate} Hz/{channel_count} ch: {error}")
        if not compatible:
            detail = "; ".join(failures)
            raise RuntimeError(
                f"麦克风 {self.device_info['name']} 没有可用采集格式：{detail}"
            )
        return compatible

    @staticmethod
    def _callback_timestamp(time_info):
        return (
            time.perf_counter()
            + time_info.inputBufferAdcTime
            - time_info.currentTime
        )

    def _callback(self, indata, frames, time_info, status):
        del frames
        timestamp = self._callback_timestamp(time_info)
        if self._stream_start_time is None:
            self._stream_start_time = timestamp
        if status.input_overflow:
            self.input_overflows += 1

        mono = np.asarray(indata, dtype=np.float32)
        mono = mono[:, 0] if mono.shape[1] == 1 else mono.mean(axis=1)
        converted, _output_start = self._resampler.process(mono)
        if len(converted):
            self._pending = np.concatenate((self._pending, converted))

        while len(self._pending) >= self.block_size:
            samples = self._pending[:self.block_size].copy()
            self._pending = self._pending[self.block_size:].copy()
            block_timestamp = (
                self._stream_start_time
                + self._emitted_samples / self.sample_rate
            )
            self._emitted_samples += self.block_size
            self._put_block(samples, block_timestamp)

    def _put_block(self, samples, timestamp):
        try:
            self.buffer.put_nowait((samples, timestamp))
        except Full:
            try:
                self.buffer.get_nowait()
                self.dropped_blocks += 1
            except Empty:
                pass
            self.buffer.put_nowait((samples, timestamp))

    def read(self, timeout=1.0):
        try:
            return self.buffer.get(timeout=timeout)
        except Empty:
            return None, None

    def status(self):
        return {
            "connected": bool(self.stream.active) and not self._released,
            "name": str(self.device_info["name"]),
            "index": int(self.device),
            "host_api": self.host_api,
            "max_input_channels": int(self.device_info["max_input_channels"]),
            "default_sample_rate": int(round(float(
                self.device_info["default_samplerate"]
            ))),
            "capture_sample_rate": int(self.capture_sample_rate),
            "capture_channels": int(self.capture_channels),
            "output_sample_rate": int(self.sample_rate),
            "output_channels": 1,
            "resampling": bool(self.resampling),
            "queued_blocks": int(self.buffer.qsize()),
            "dropped_blocks": int(self.dropped_blocks),
            "input_overflows": int(self.input_overflows),
        }

    def release(self):
        if not self._released:
            self.stream.stop()
            self.stream.close()
            self._released = True


if __name__ == "__main__":
    microphone = None
    try:
        microphone = Microphone()
        print("Microphone started:", microphone.status())
        print("Press Ctrl+C to exit.\n")
        previous_time = time.perf_counter()
        while True:
            samples, _timestamp = microphone.read()
            if samples is None:
                print("\nNo audio data received.")
                continue
            rms = float(np.sqrt(np.mean(samples ** 2)))
            dbfs = 20.0 * np.log10(max(rms, 1e-8))
            if time.perf_counter() - previous_time >= 0.1:
                previous_time = time.perf_counter()
                level = int(np.clip((dbfs + 60.0) / 60.0, 0.0, 1.0) * 30)
                bar = "#" * level + "-" * (30 - level)
                print(
                    f"\r[{bar}] RMS: {rms:.5f} | dBFS: {dbfs:7.2f} | "
                    f"Dropped: {microphone.dropped_blocks} | "
                    f"Overflow: {microphone.input_overflows}",
                    end="", flush=True,
                )
    except KeyboardInterrupt:
        print("\nMicrophone test stopped.")
    finally:
        if microphone is not None:
            microphone.release()
        print("Microphone released.")
