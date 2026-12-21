"""One socket owner, one replaceable target, no queued automatic commands."""
import logging
import threading
import time
from config import lighting_config as cfg


def next_change(dps, lux, kelvin):
    low, high = cfg.K_RANGE
    targets = {"brightness": max(1, round(100*lux/cfg.MAX_LUX)),
               "temperature": round(100*(kelvin-low)/(high-low))}
    if dps.get("power") is None:
        return None
    if not lux:
        return ("power", False) if dps["power"] else None
    if not dps["power"]:
        return ("power", True)
    errors = {}
    for key, target in targets.items():
        current = dps.get(key+"_percent")
        if current is not None and abs(target-current) >= cfg.DEADBAND_PERCENT:
            errors[key] = target-current
    if errors:
        key = max(errors, key=lambda k: abs(errors[k]))
        return key, dps[key+"_percent"] + max(-cfg.STEP_PERCENT,min(cfg.STEP_PERCENT, errors[key]))


class LampBridge:
    def __init__(self):
        self.status = dict(connected=False, dps={})
        self.stop = threading.Event()
        self.thread = None
        self.target = None
        self.mode = "automatic"
        self.lock = threading.Lock()
        self.pending = {}

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop.clear()
        self.thread = threading.Thread(target=self.run, daemon=True, name="tuya")
        self.thread.start()

    def switch(self, mode):
        with self.lock:
            self.target = None
            self.pending.clear()
            self.mode = mode

    def manual(self, key, value):
        with self.lock:
            if self.mode != "manual" or not self.status["connected"]:
                raise RuntimeError("请连接灯具并切换到手动模式")
            if key == "power":
                self.pending.clear()
            self.pending[key] = value

    def run(self):
        try:
            from .lamp_controller import LampController
            lamp = LampController()
        except Exception as exc:
            self.status = dict(connected=False, dps={}, error="灯具配置或依赖异常 "+type(exc).__name__)
            return
        poll = send = 0
        online = last = None
        try:
            while not self.stop.wait(.1):
                now = time.monotonic()
                command = None
                with self.lock:
                    target = self.target
                    if now >= send and self.status["connected"]:
                        if self.mode == "manual" and self.pending:
                            key = next(iter(self.pending))
                            command = key, self.pending.pop(key)
                        elif self.mode == "physical" and target and now-target[0] < .6:
                            command = next_change(self.status["dps"], *target[1:])
                            if command == last:
                                command = None
                if not command and now < poll:
                    continue
                try:
                    if command:
                        result = getattr(lamp, "set_"+command[0])(command[1])
                    else:
                        result = lamp.get_status()
                    last = command
                    self.status = dict(connected=result["connected"], dps=result["dps"],
                                       last_success_at=result["last_success_at"],
                                       error=None if result["connected"] else "局域网读取失败")
                except Exception:
                    self.status = dict(connected=False, dps={}, error="灯具通信失败")
                if self.status["connected"] != online:
                    online = self.status["connected"]
                    logging.getLogger("uvicorn.error").info("灯具%s", "在线" if online else "离线")
                if not self.status["connected"]:
                    with self.lock:
                        self.target = None
                        self.pending.clear()
                poll = time.monotonic()+cfg.POLL_SECONDS
                if command:
                    send = time.monotonic()+cfg.COMMAND_INTERVAL
        finally:
            lamp.close()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
