"""One socket owner, one replaceable target, no queued automatic commands."""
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


def percentages(lux, kelvin):
    low, high = cfg.K_RANGE
    return (max(1, min(100, round(100*lux/cfg.MAX_LUX))) if lux else 0,
            max(0, min(100, round(100*(kelvin-low)/(high-low)))))


class Fade:
    def __init__(self, demo):
        self.interval = cfg.DEMO_INTERVAL if demo else cfg.COMMAND_INTERVAL
        self.deadband = cfg.DEMO_DEADBAND if demo else cfg.DEADBAND_PERCENT
        self.step_limit = cfg.DEMO_STEP if demo else cfg.STEP_PERCENT
        self.demo = demo
        self.goal = None

    def step(self, now, current, goal):
        if self.goal is None or max(abs(a-b) for a,b in zip(goal,self.goal)) >= self.deadband:
            self.start, self.origin, self.goal = now, current, goal
            distance = max(abs(a-b) for a,b in zip(goal,current))
            # Peak derivative of smoothstep is 1.5.
            planned = cfg.FADE_MIN
            if self.demo:
                planned = cfg.DEMO_FADE_MIN+(cfg.DEMO_FADE_MAX-cfg.DEMO_FADE_MIN)*distance/100
            self.duration = max(planned, 1.5*distance*self.interval/self.step_limit)
        u = min(1., max(0., (now-self.start)/self.duration))
        s = u*u*(3-2*u)
        changes = {}
        for key, a,b,x in zip(("brightness","temperature"),self.origin,self.goal,current):
            if abs(x-b) < self.deadband and abs(a-b) < self.deadband:
                continue
            delta = round(a+(b-a)*s)-x
            if delta*(b-x) > 0:
                changes[key] = x+max(-self.step_limit,min(self.step_limit,delta))
        return changes


class LampBridge:
    def __init__(self):
        self.status = dict(connected=False, dps={})
        self.stop = threading.Event()
        self.thread = None
        self.target = None
        self.mode = "automatic"
        self.lock = threading.Lock()
        self.pending = {}
        self.epoch = 0
        self.commanded = None

    def publish(self, target):
        with self.lock:
            if target is None and self.target is not None:
                self.epoch += 1
            self.target = target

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
            self.epoch += 1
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
        try:
            self._serve(lamp)
        finally:
            lamp.close()

    def _serve(self, lamp):
        poll = send = failures = write_failures = turn = 0
        epoch = fade = None
        combined = True
        check_pair = None
        was_active = False
        while not self.stop.wait(.04):
            now = time.monotonic()
            command = changes = None
            with self.lock:
                target = self.target
                if epoch != self.epoch:
                    epoch, fade = self.epoch, None
                active = bool(self.mode == "physical" and target and now-target[0] < cfg.TARGET_TTL)
                if active and not was_active and self.status["connected"]:
                    poll = now  # start from a fresh read after idle or manual operation
                was_active = active
                if not active:
                    fade = None
                elif fade is None and self.status["connected"] and now < poll:
                    poll = min(poll, now+cfg.ACTIVE_POLL)
                if self.status["connected"] and self.mode == "manual" and self.pending:
                    key = next(iter(self.pending))
                    command = key, self.pending.pop(key)
                elif active and self.status["connected"] and now >= send and now < poll:
                    _, lux, kelvin, demo = target
                    dps = self.status["dps"]
                    if dps.get("power") is None:
                        continue
                    if bool(lux) != dps["power"]:
                        command = "power", bool(lux)
                        fade = None
                    elif lux and self.commanded is not None:
                        fade = fade or Fade(demo)
                        changes = fade.step(now, self.commanded, percentages(lux,kelvin))
                        if changes and not combined:
                            key = ("brightness","temperature")[turn]
                            if key not in changes:
                                key = next(iter(changes))
                            changes = {key:changes[key]}
                            turn = int(key == "brightness")
            if not changes and not command and now < poll:
                continue
            # Never hold the mode lock during network I/O.
            if changes or command:
                with self.lock:
                    if epoch != self.epoch or self.stop.is_set():
                        continue
                    if active and (not self.target or self.target[1:] != target[1:]):
                        continue
            try:
                if changes:
                    lamp.send_white(**changes)
                    self.commanded = tuple(changes.get(k,x) for k,x in zip(("brightness","temperature"),self.commanded))
                    if len(changes) == 2:
                        check_pair = self.commanded
                    send = now+fade.interval
                    poll = min(poll, now+cfg.ACTIVE_POLL)
                    failures = write_failures = 0
                    continue
                result = getattr(lamp,"set_"+command[0])(command[1]) if command else lamp.get_status()
                if command and active:
                    send = now+(cfg.DEMO_INTERVAL if demo else cfg.COMMAND_INTERVAL)
                if not result["connected"]:
                    raise ConnectionError()
                if command:
                    write_failures = 0
                dps = result["dps"]
                pair = dps.get("brightness_percent"), dps.get("temperature_percent")
                if check_pair and not command and self.commanded and pair != self.commanded:
                    combined = False
                check_pair = None
                self.commanded = pair if None not in pair and 1 <= pair[0] <= 100 and 0 <= pair[1] <= 100 else None
                self.status = dict(connected=True, dps=dps, last_success_at=result.get("last_success_at"))
                failures = 0
                poll = time.monotonic()+(cfg.ACTIVE_POLL if active else cfg.POLL_SECONDS)
            except Exception:
                if changes and len(changes) == 2:
                    combined = False
                if changes or command:
                    write_failures += 1
                failures = max(failures+1, write_failures)
                self.status = dict(connected=False, dps={}, error="灯具通信失败，等待重连")
                self.commanded = check_pair = fade = None
                with self.lock:
                    self.target = None
                    self.pending.clear()
                poll = time.monotonic()+min(cfg.MAX_BACKOFF, 2**min(failures,6))

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
