import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from src.acquisition.camera import Camera
from src.acquisition.microphone import (
    Microphone,
    _StreamingLinearResampler,
    find_input_device,
)


class FakeCapture:
    def __init__(self):
        self.set_calls = []
        self.opened = True
        self.values = {
            cv2.CAP_PROP_FRAME_WIDTH: 1920.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 1080.0,
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FOURCC: float(cv2.VideoWriter_fourcc(*"MJPG")),
        }

    def isOpened(self):
        return self.opened

    def set(self, key, value):
        self.set_calls.append((key, value))
        return True

    def get(self, key):
        return self.values.get(key, 0.0)

    def getBackendName(self):
        return "DSHOW"

    def release(self):
        self.opened = False


class FakeStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.active = False

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        pass


class FormatAwareFakeStream(FakeStream):
    def start(self):
        if int(self.kwargs["samplerate"]) == 16000:
            raise RuntimeError("driver rejected format")
        super().start()


class AcquisitionDeviceTests(unittest.TestCase):
    def test_camera_applies_mjpg_again_after_resolution_and_fps(self):
        capture = FakeCapture()
        with patch("src.acquisition.camera.cv2.VideoCapture", return_value=capture):
            camera = Camera(backend=cv2.CAP_DSHOW)
        properties = [key for key, _value in capture.set_calls]
        self.assertEqual(properties, [
            cv2.CAP_PROP_FOURCC,
            cv2.CAP_PROP_FRAME_WIDTH,
            cv2.CAP_PROP_FRAME_HEIGHT,
            cv2.CAP_PROP_FPS,
            cv2.CAP_PROP_FOURCC,
        ])
        self.assertEqual(camera.status()["codec"], "MJPG")
        camera.release()

    def test_named_microphone_prefers_requested_host_api(self):
        devices = [
            {"name": "Built-in Mic", "max_input_channels": 2, "hostapi": 0},
            {"name": "HD Pro Webcam C920", "max_input_channels": 1, "hostapi": 0},
            {"name": "HD Pro Webcam C920", "max_input_channels": 1, "hostapi": 1},
        ]
        host_apis = [{"name": "MME"}, {"name": "Windows WASAPI"}]
        with patch("src.acquisition.microphone.sd.query_devices", return_value=devices), \
             patch("src.acquisition.microphone.sd.query_hostapis", return_value=host_apis):
            self.assertEqual(find_input_device(preferred_host_api="MME"), 1)
            self.assertEqual(find_input_device(preferred_host_api="WASAPI"), 2)

    def test_resampler_preserves_duration_across_chunks(self):
        resampler = _StreamingLinearResampler(44100, 16000)
        output = []
        signal = np.sin(
            2 * np.pi * 440 * np.arange(4410, dtype=np.float64) / 44100
        ).astype(np.float32)
        for chunk in np.array_split(signal, 7):
            converted, _start = resampler.process(chunk)
            output.append(converted)
        converted = np.concatenate(output)
        self.assertEqual(len(converted), 1600)
        self.assertTrue(np.isfinite(converted).all())

    def test_microphone_retries_default_rate_when_open_rejects_16khz(self):
        devices = [{
            "name": "HD Pro Webcam C920", "max_input_channels": 1,
            "hostapi": 0, "default_samplerate": 44100.0,
        }]

        def query_devices(device=None, kind=None):
            del kind
            return devices if device is None else devices[int(device)]

        with patch("src.acquisition.microphone.sd.query_devices", side_effect=query_devices), \
             patch("src.acquisition.microphone.sd.query_hostapis", return_value=[{"name": "MME"}]), \
             patch("src.acquisition.microphone.sd.check_input_settings", return_value=None), \
             patch("src.acquisition.microphone.sd.InputStream", side_effect=lambda **kwargs: FormatAwareFakeStream(**kwargs)):
            microphone = Microphone()
        self.assertEqual(microphone.capture_sample_rate, 44100)
        self.assertTrue(microphone.resampling)
        microphone.release()

    def test_microphone_falls_back_to_native_rate_and_outputs_16khz_mono(self):
        devices = [
            {"name": "Built-in Mic", "max_input_channels": 2, "hostapi": 0,
             "default_samplerate": 48000.0},
            {"name": "HD Pro Webcam C920", "max_input_channels": 2, "hostapi": 0,
             "default_samplerate": 44100.0},
        ]
        host_apis = [{"name": "MME"}]

        def query_devices(device=None, kind=None):
            del kind
            return devices if device is None else devices[int(device)]

        def check_settings(**kwargs):
            if int(kwargs["samplerate"]) == 16000 or kwargs["channels"] == 1:
                raise ValueError("unsupported")

        with patch("src.acquisition.microphone.sd.query_devices", side_effect=query_devices), \
             patch("src.acquisition.microphone.sd.query_hostapis", return_value=host_apis), \
             patch("src.acquisition.microphone.sd.check_input_settings", side_effect=check_settings), \
             patch("src.acquisition.microphone.sd.InputStream", side_effect=lambda **kwargs: FakeStream(**kwargs)):
            microphone = Microphone()
            frames = np.column_stack((
                np.ones(1411, dtype=np.float32),
                np.zeros(1411, dtype=np.float32),
            ))
            time_info = SimpleNamespace(inputBufferAdcTime=10.0, currentTime=10.0)
            callback_status = SimpleNamespace(input_overflow=False)
            microphone._callback(frames, len(frames), time_info, callback_status)
            samples, timestamp = microphone.read(timeout=0.01)

        self.assertEqual(microphone.capture_sample_rate, 44100)
        self.assertEqual(microphone.capture_channels, 2)
        self.assertTrue(microphone.resampling)
        self.assertEqual(samples.shape, (512,))
        self.assertAlmostEqual(float(samples.mean()), 0.5, places=5)
        self.assertIsNotNone(timestamp)
        self.assertEqual(microphone.status()["output_sample_rate"], 16000)
        microphone.release()


if __name__ == "__main__":
    unittest.main()
