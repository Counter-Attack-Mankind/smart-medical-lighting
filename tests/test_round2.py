import unittest
from src.lighting.bridge import next_change
from src.system.lighting_controller import LightingController
from src.system.fusion_analyzer import FusionAnalyzer


class RoundTwoTests(unittest.TestCase):
    def test_no_motion_or_expired_speech(self):
        system = FusionAnalyzer()
        audio = dict(available=True, analysis=dict(transcription=dict(
            text="请开灯", emotion="happy", is_current=False)))
        pose = dict(available=True, analysis=dict(intensity={}, activity_score=None))
        result = system.analyze(pose, None, audio, 1)
        self.assertIsNone(result["arousal"])
        self.assertIsNone(result["semantic"]["lighting_request"])
        self.assertEqual(result["status"], "insufficient")

    def test_physical_gate_and_manual_priority(self):
        controller = LightingController()
        fusion = dict(status="confirmed", confirmed_state="pleasant_active",
                      effective_weights=dict(valence=dict(face=1), arousal=dict(pose=1)))
        controller.update(fusion, 0)
        self.assertIsNone(controller.bridge.target)
        controller.set_mode("physical")
        controller.update(fusion, 1)
        self.assertIsNotNone(controller.bridge.target)
        controller.suspend()
        self.assertIsNone(controller.bridge.target)
        controller.update(dict(fusion,status="insufficient"), 2)
        self.assertIsNone(controller.bridge.target)
        controller.set_mode("manual")
        controller.bridge.status = dict(connected=True)
        controller.bridge.manual("brightness", 45)
        controller.bridge.manual("brightness", 32)
        self.assertEqual(controller.bridge.pending, {"brightness": 32})
        controller.set_mode("automatic")
        self.assertFalse(controller.bridge.pending)

    def test_gradual_device_mapping(self):
        current = dict(power=True, brightness_percent=50, temperature_percent=50)
        self.assertIsNone(next_change(current, 305, 4600))
        self.assertEqual(next_change(current, 600, 4600), ("brightness",55))
        self.assertEqual(next_change(current, 300, 2700), ("temperature",45))

    def test_single_face_never_confirms(self):
        fusion = FusionAnalyzer()
        for t in range(10):
            face = dict(available=True, captured_at=t, analysis=dict(stable_expression="anxiety"))
            result = fusion.analyze(None, face, None, t)
        self.assertEqual(result["status"], "insufficient")
        self.assertEqual(result["confirmed_state"], "unknown")
