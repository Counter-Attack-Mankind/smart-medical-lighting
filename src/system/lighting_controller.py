"""Rate-limited virtual lighting controller with manual priority."""

import time
from src.lighting.bridge import LampBridge, Fade, percentages
from config import fusion_config, lighting_config as cfg
from config.live_config import LABELS
from .demo_events import DemoEvents


class LightingController:
    def __init__(self):
        self.mode, self.current_lux, self.target_lux = "automatic", cfg.DEFAULT_LUX, cfg.DEFAULT_LUX
        self.reason, self.status, self.last_update, self.last_request_signature = "automatic fusion control", "holding", None, None
        self.kelvin = 4000
        self.bridge = LampBridge()
        self.events = DemoEvents()
        self.profile = "STANDARD"
        self.fade = None
        self.current_temp = percentages(self.current_lux,self.kelvin)[1]
        self.safe = False

    def set_profile(self, profile, now=None):
        if profile not in ("STANDARD","DEMO"):
            raise ValueError("invalid profile")
        if profile != self.profile:
            self.suspend()
            self.profile = profile
            self.events.reset(now if now is not None else -float("inf"))
            self.target_lux = self.current_lux

    def start(self):
        self.bridge.start()

    def close(self):
        self.suspend()
        self.events = DemoEvents()
        self.bridge.close()

    def suspend(self):
        self.bridge.publish(None)
        self.fade = None
        self.safe = False
        if self.mode != "manual":
            self.status = "holding"

    def reset_timebase(self):
        self.suspend()
        self.events = DemoEvents()
        self.last_update = self.last_request_signature = None
        self.target_lux = self.current_lux
        self.kelvin = 4000
        self.current_temp = percentages(self.current_lux,self.kelvin)[1]

    def set_mode(self, mode, now=None):
        if mode not in ("manual", "automatic", "physical"):
            raise ValueError("invalid mode")
        if mode == self.mode:
            return
        if "manual" in (mode,self.mode):
            self.events.reset(now if now is not None else -float("inf"))
        self.suspend()
        self.bridge.switch(mode)
        self.mode, self.reason, self.status = mode, ("automatic fusion control" if mode != "manual" else "manual control"), ("confirmed" if mode == "manual" else "holding")

    def set_manual_lux(self, value):
        value = float(value)
        if not cfg.MIN_LUX <= value <= cfg.MAX_LUX:
            raise ValueError("lux is outside the allowed range")
        if self.mode != "manual":
            raise RuntimeError("manual lux requires manual mode")
        self.target_lux = self.current_lux = value
        self.reason, self.status = "manual target", "confirmed"

    def _automatic_target(self, fusion):
        semantic = (fusion or {}).get("semantic") or {}
        request = semantic.get("lighting_request")
        observation_id = semantic.get("observation_id")
        if request:
            if request in cfg.LIGHTING_REQUEST_LUX:
                self.last_request_signature = (observation_id, request)
                return cfg.LIGHTING_REQUEST_LUX[request], f"explicit request: {request}"
            if (observation_id, request) != self.last_request_signature:
                self.last_request_signature = (observation_id, request)
                delta = cfg.RELATIVE_REQUEST_STEP_LUX if request == "brighter" else -cfg.RELATIVE_REQUEST_STEP_LUX
                self.target_lux += delta
            return self.target_lux, f"explicit request: {request}"
        if semantic.get("rest_intent"):
            return cfg.REST_INTENT_LUX, "explicit rest intent"
        state = (fusion or {}).get("confirmed_state")
        if state in cfg.STATE_TARGET_LUX:
            return cfg.STATE_TARGET_LUX[state], f"confirmed state: {state}"
        return None, "insufficient information; holding illuminance"

    def _demo(self, timestamp, face, pose):
        match = self.events.update(timestamp,face,pose)
        if not match:
            self.suspend()
            self.target_lux = self.current_lux
            low,high = cfg.K_RANGE
            self.kelvin = round(low+(high-low)*self.current_temp/100)
            self.reason = "等待有效组合"
            return self.snapshot()
        brightness,cool = cfg.DEMO_TARGETS[match]
        low,high = cfg.K_RANGE
        self.kelvin = round(low+(high-low)*cool/100)
        self.target_lux = brightness*cfg.MAX_LUX/100
        self.status = "confirmed"
        self.reason = f"{LABELS[match[0]]} + {match[1]}"
        self.fade = self.fade or Fade(True)
        current = (round(100*self.current_lux/cfg.MAX_LUX), self.current_temp)
        values = self.fade.step(timestamp,current,(brightness,cool))
        self.current_lux = values.get("brightness",current[0])*cfg.MAX_LUX/100
        self.current_temp = values.get("temperature",current[1])
        self.safe = self.mode == "physical"
        self.bridge.publish((time.monotonic(),self.target_lux,self.kelvin,True) if self.safe else None)
        return self.snapshot()

    def update(self, fusion=None, timestamp=None, *, face=None, pose=None):
        timestamp = time.perf_counter() if timestamp is None else float(timestamp)
        dt, self.last_update = (0.0 if self.last_update is None else max(0.0, timestamp - self.last_update)), timestamp
        if self.mode != "manual" and self.profile == "DEMO":
            return self._demo(timestamp,face,pose)
        if self.mode != "manual":
            target, self.reason = self._automatic_target(fusion)
            state = (fusion or {}).get("confirmed_state")
            if state in cfg.STATE_K and (fusion or {}).get("status") == "confirmed":
                self.kelvin = cfg.STATE_K[state]
            semantic = (fusion or {}).get("semantic") or {}
            if (fusion or {}).get("status") == "insufficient" and not (semantic.get("lighting_request") or semantic.get("rest_intent")):
                target = None
                self.target_lux = self.current_lux
                self.reason = "insufficient information; holding illuminance"
            if target is not None:
                self.target_lux = max(cfg.MIN_LUX, min(cfg.MAX_LUX, float(target)))
            self.status = "confirmed" if target is not None else "holding"
        difference = self.target_lux - self.current_lux
        rate = cfg.RISE_RATE_LUX_PER_SECOND if difference >= 0 else cfg.FALL_RATE_LUX_PER_SECOND
        step = min(abs(difference), rate * min(dt, 0.5))
        self.current_lux += step if difference >= 0 else -step
        if self.profile == "STANDARD":
            goal = percentages(self.target_lux,self.kelvin)
            self.current_temp += max(-2,min(2,goal[1]-self.current_temp))
        contributors = {name for row in (fusion or {}).get("effective_weights", {}).values()
                        for name, weight in row.items() if weight}
        safe = (self.mode == "physical" and len(contributors) >= fusion_config.MIN_MODALITIES
                and fusion.get("status") == "confirmed"
                and fusion.get("confirmed_state") in cfg.STATE_K)
        self.safe = safe
        self.bridge.publish((time.monotonic(), self.target_lux, self.kelvin, False) if safe else None)
        return self.snapshot()

    def snapshot(self):
        target = percentages(self.target_lux,self.kelvin)
        current = round(100*self.current_lux/cfg.MAX_LUX), self.current_temp
        device = self.bridge.status
        physical = self.mode == "physical"
        if physical:
            current = self.bridge.commanded if device["connected"] else None
        if self.mode == "manual":
            progress = "手动控制"
        elif physical and not device["connected"]:
            progress = "设备离线"
        elif (physical and not self.safe) or self.status == "holding":
            progress = "等待确认"
        elif current is None:
            progress = "等待读取"
        else:
            band = cfg.DEMO_DEADBAND if self.profile == "DEMO" else cfg.DEADBAND_PERCENT
            labels = [("渐亮","渐暗"),("变冷","变暖")]
            actions = [pair[int(a>b)] for a,b,pair in zip(current,target,labels) if abs(a-b)>=band]
            progress = " · ".join(actions) or "已到达目标"
            if physical:
                d = device["dps"]
                if d.get("power") != bool(target[0]):
                    progress = "等待电源回读"
                elif not target[0]:
                    progress = "已关灯"
                elif not actions and (d.get("brightness_percent"),d.get("temperature_percent")) != current:
                    progress = "等待回读"
        pair = self.events.match
        combination = f"{LABELS[pair[0]]} + {pair[1]}" if pair else None
        return dict(mode=self.mode, profile=self.profile, combination=combination,
                    current_lux=round(self.current_lux,2),
                    target_lux=round(self.target_lux,2), target_percent=target, current_percent=current,
                    reason=self.reason, status=self.status, progress=progress, target_k=self.kelvin,
                    device=device, is_simulated=not physical)
