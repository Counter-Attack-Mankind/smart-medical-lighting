import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from config import fusion_config, lighting_config
from src.face.face_roi import FaceRoiExtractor, LEFT_EYE_INDICES, RIGHT_EYE_INDICES
from src.face.runtime import ExpressionStream, CLASS_NAMES
from src.lighting.bridge import Fade, LampBridge
from src.pose.upper import UpperBody
from src.pose.skeleton import filter_points
from src.system.lighting_controller import LightingController
from src.system.fusion_analyzer import FusionAnalyzer


class FaceTests(unittest.TestCase):
    def setUp(self):
        roi = FaceRoiExtractor.__new__(FaceRoiExtractor)
        roi.align, roi.expansion, roi.output_size = True,1.3,160
        roi.last_timestamp_ms, roi.generation = -1,0
        roi.previous = roi.pending = None
        roi.landmarker = Mock()
        self.result = NS(face_landmarks=[])
        roi.landmarker.detect_for_video.return_value = self.result
        self.frame = np.zeros((400,640,3),np.uint8)
        self.frame[:,:,2] = np.arange(640)//3
        self.engine = Mock()
        self.engine.predict.return_value = NS(probabilities=[0]*3+[1]+[0]*7,top_indices=[3],latency_ms=5)
        with patch("src.face.runtime.FaceRoiExtractor",return_value=roi):
            self.stream = ExpressionStream({"mae":self.engine})
        self.place(100)

    def place(self,x):
        def point(a,b):
            return NS(x=(a+x)/640,y=b/400)
        points = [point(0,190) for _ in range(478)]
        points[2:4] = [point(-75,100),point(75,270)]
        for i in LEFT_EYE_INDICES:
            points[i] = point(-35,150)
        for i in RIGHT_EYE_INDICES:
            points[i] = point(35,160)
        self.result.face_landmarks = [points]

    def test_edge_alignment_and_switch(self):
        roi = self.stream.roi
        face = roi.detect(self.frame,0)
        self.assertTrue(face.valid)
        self.assertGreater(face.alignment_degrees,0)
        self.assertEqual(face.roi_rgb.shape,(160,160,3))
        self.assertTrue((np.diff(face.roi_rgb[:,:,0].astype(int),axis=1)>=0).all())
        self.assertFalse(face.preview[:,:,0].any())
        self.place(500)
        self.assertFalse(roi.detect(self.frame,.1).valid)
        self.assertTrue(roi.detect(self.frame,.2).valid)
        self.assertEqual(roi.generation,1)
        self.place(10)
        self.assertFalse(roi.detect(self.frame,.3).valid)

    def test_gaps(self):
        for i in range(46):
            data,preview = self.stream.process(self.frame,i/22,False)
        self.assertEqual(data["stable_expression"],"happiness")
        self.assertEqual(set(CLASS_NAMES),set(fusion_config.FACE_SCORES).intersection(CLASS_NAMES))
        self.result.face_landmarks = []
        for t,state in [(2.15,"SHORT_LOST"),(2.5,"REACQUIRING")]:
            data,view = self.stream.process(self.frame,t,False)
            self.assertIs(view,preview)
            self.assertEqual(data["tracking"],state)
            self.assertFalse(data["reliability"]["reliable"])
            self.assertEqual(data["samples"],16)
        self.assertEqual(self.engine.predict.call_count,1)
        self.place(103)
        self.assertEqual(self.stream.process(self.frame,2.6,False)[0]["samples"],16)
        self.result.face_landmarks = []
        self.assertEqual(self.stream.process(self.frame,3.5,False)[0]["samples"],0)
        self.place(103)
        self.assertEqual(self.stream.process(self.frame,3.6,False)[0]["samples"],1)


class BodyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = tomllib.loads((Path(__file__).parents[1]/"config/settings.toml").read_text("utf8"))
        self.x = np.zeros((33,2))
        self.x[[0,2,5,11,12,13,14,15,16]] = [[300,100],[280,80],[320,80],
            [400,200],[200,200],[440,300],[160,300],[430,390],[170,390]]
        self.v = (self.x[:,0]>0).astype(float)

    def test_gestures(self):
        for name in ("静止","单手举起","双手举起","挥手","拍手","双手抱头","捂脸","点头","摇头","抱胸",
                     "快速挥臂","揉搓双手","身体摇晃","身体前倾","剧烈上肢活动"):
            with self.subTest(name=name):
                upper = UpperBody(self.cfg)
                labels = set()
                peak = 0
                for i in range(45):
                    t = i/15
                    x = self.x.copy()
                    wave = np.sin(9*t)
                    if name == "静止": x[0,1] += 1.5*wave
                    if name == "单手举起": x[15] = [420,80]
                    if name == "双手举起": x[15:17,1] = 30
                    if name == "挥手": x[15] = [470+70*wave,65]
                    if name == "拍手": x[15:17] = [[355+50*wave,250],[245-50*wave,250]]
                    if name == "双手抱头": x[15:17] = [[360,90],[240,90]]
                    if name == "捂脸": x[15] = [310,110]
                    if name == "点头": x[0,1] += 25*wave
                    if name == "摇头": x[0,0] += 45*wave
                    if name == "抱胸": x[15:17] = [[230,235],[370,235]]
                    if name == "快速挥臂": x[[13,15],0] += 180*wave
                    if name == "剧烈上肢活动": x[13:17,0] += 180*wave
                    if name == "揉搓双手": x[15:17] = [[320+12*wave,260],[280-12*wave,260]]
                    if name == "身体摇晃": x[:,0] += 65*wave
                    if name == "身体前倾" and i>10:
                        x[11,0] += 25
                        x[12,0] -= 25
                        x[0,1] += 25
                    scores = upper.update(NS(x=x,t=t,confidence=self.v))
                    if scores:
                        peak = max(peak,scores["可见区域"])
                        self.assertIsNone(scores["下肢"])
                    labels.add(upper.current)
                self.assertIn(name,labels)
                self.assertEqual(upper.mode,"UPPER_BODY")
                if name == "静止": self.assertLess(peak,4)
                if name == "挥手": self.assertGreater(peak,12)

    def test_occlusion_and_brief_touch(self):
        upper = UpperBody(self.cfg)
        for i in range(30):
            x,v = self.x.copy(),self.v.copy()
            if i < 8:
                x[15] = [300,100]
            if i >= 12:
                v[15:17] = 0
            scores = upper.update(NS(x=x,t=i/15,confidence=v))
            self.assertNotIn(upper.current,("捂脸","挥手","拍手"))
        self.assertIsNone(scores["手腕"])
        self.assertFalse(upper.update(NS(x=x,t=2,confidence=v*0)))
        self.assertIsNone(upper.current)

    def test_visibility(self):
        upper = UpperBody(self.cfg)
        raw = np.ones((33,4))
        raw[23:,1] = 1.1
        v = filter_points(raw,.4)[:,2]>0
        for i in range(3): upper.visibility(v,200)
        v[15:17] = False
        upper.visibility(v,200)
        self.assertEqual(upper.mode,"UPPER_BODY")
        v[11] = False
        for i in range(3): upper.visibility(v,200)
        self.assertEqual(upper.mode,"PARTIAL_BODY")
        for i in range(3): upper.visibility(np.ones(33,bool),200)
        self.assertEqual(upper.mode,"FULL_BODY")
        upper.visibility(np.zeros(33,bool),0)
        self.assertEqual(upper.mode,"UNAVAILABLE")


class LightTests(unittest.TestCase):
    def test_profile(self):
        for profile,at in (("STANDARD",3),("DEMO",2)):
            fusion = FusionAnalyzer()
            fusion.profile = profile
            controller = LightingController()
            controller.set_profile(profile)
            for t in range(at+1):
                data = fusion.analyze(dict(available=True,captured_at=t,analysis=dict(intensity={},activity_score=.8)),
                                      dict(available=True,captured_at=t,analysis=dict(stable_expression="happiness")),None,t)
                self.assertEqual(data["status"],"confirmed" if t==at else "pending")
            state = controller.update(data,at)
            self.assertEqual(state["target_percent"][0],80 if at==2 else 50)

    def test_fade(self):
        f = Fade(True)
        current = (20,5)
        for i in range(90):
            goal = (80,95) if i<12 or i>=45 else (20,5)
            changes = f.step(i*.36,current,goal)
            updated = tuple(changes.get(k,v) for k,v in zip(("brightness","temperature"),current))
            self.assertLessEqual(max(abs(a-b) for a,b in zip(current,updated)),5)
            if i==44: self.assertEqual(updated,goal)
            current = updated
        self.assertEqual(current,goal)
        self.assertFalse(f.step(34,current,(81,94)))
        self.assertEqual(f.start,45*.36)

    def test_device_mapping(self):
        from src.lighting.lamp_controller import LampController
        import threading
        lamp = LampController.__new__(LampController)
        lamp._lock = threading.Lock()
        lamp._last_successful_status = {"dps":{"21":"white"}}
        lamp._lamp = Mock()
        lamp._lamp.set_multiple_values.return_value = {}
        lamp.send_white(1,100)
        lamp._lamp.set_multiple_values.assert_called_once_with({"22":10,"23":1000})
        lamp._lamp.status.assert_not_called()
        with self.assertRaises(ValueError):
            lamp.send_white(0,50)

    def test_device_reaches_both_endpoints(self):
        bridge = LampBridge()
        bridge.switch("physical")
        lamp = Mock()
        now = 0
        writes = []
        dps = dict(power=True,brightness_percent=20,temperature_percent=20)
        def tick(dt):
            nonlocal now
            now += dt
            if now < 9:
                bridge.publish((now,480,5740,True))
            elif now < 18:
                bridge.publish((now,120,3460,True))
            elif bridge.mode != "manual":
                bridge.switch("manual")
            return now>20
        def send(**changes):
            self.assertEqual(bridge.mode,"physical")
            for k,value in changes.items():
                self.assertLessEqual(abs(dps[k+"_percent"]-value),5)
                dps[k+"_percent"] = value
            writes.append((now,dps["brightness_percent"],dps["temperature_percent"]))
        lamp.send_white.side_effect = send
        lamp.get_status.side_effect = lambda: dict(connected=True,dps=dps.copy())
        bridge.stop.wait = tick
        with patch("src.lighting.bridge.time.monotonic",side_effect=lambda:now):
            bridge._serve(lamp)
        self.assertEqual(max(v for _,v,_ in writes),80)
        self.assertEqual(writes[-1][1:],(20,20))
        self.assertTrue(all(a==b for _,a,b in writes))
        self.assertLess(lamp.get_status.call_count,len(writes))

    def test_socket(self):
        bridge = LampBridge()
        bridge.switch("physical")
        lamp = Mock()
        dps = dict(power=True,brightness_percent=20,temperature_percent=10)
        now = 0
        sent = []
        def tick(dt):
            nonlocal now
            now += dt
            bridge.publish((now,480,5740,True))
            return now>26
        def send(**changes):
            if not sent:
                sent.append((now,changes))
                raise TimeoutError()
            for key,value in changes.items():
                self.assertLessEqual(abs(value-dps[key+"_percent"]),5)
                dps[key+"_percent"] = value
            sent.append((now,changes))
        lamp.send_white.side_effect = send
        lamp.get_status.side_effect = lambda: dict(connected=True,dps=dps.copy())
        bridge.stop.wait = tick
        with patch("src.lighting.bridge.time.monotonic",side_effect=lambda:now):
            bridge._serve(lamp)
        self.assertTrue(bridge.status["connected"])
        self.assertEqual(bridge.commanded,(80,80))
        self.assertEqual(len(sent[0][1]),2)
        self.assertTrue(all(len(c)==1 for _,c in sent[1:]))
        self.assertTrue(all(b[0]-a[0]>=lighting_config.DEMO_INTERVAL for a,b in zip(sent,sent[1:])))
