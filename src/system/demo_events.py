"""Match fresh observations on the source clock. Only a confirmed pair changes the latch."""
from config import lighting_config as cfg


class DemoEvents:
    def __init__(self):
        self.match = None
        self.faces = {}
        self.actions = {}
        self.expression = self.neutral_since = None
        self.started = self.last_prediction = self.seen = -float("inf")
        self.generation = None
        self.after = -float("inf")

    def reset(self, now):
        self.__init__()
        self.after = now

    @staticmethod
    def observation(module, now):
        if not module or not module.get("available") or module.get("target_detected") is False:
            return None
        stamp = module.get("captured_at")
        if stamp is None or not 0 <= now-stamp <= cfg.DEMO_MAX_GAP:
            return None
        return stamp

    def update(self, now, face, pose):
        ft = self.observation(face,now)
        pt = self.observation(pose,now)
        if self.neutral_since is not None and now-self.seen > cfg.DEMO_MAX_GAP:
            self.neutral_since = None
        if ft is not None or pt is not None:
            seen = max(t for t in (ft,pt) if t is not None)
            if self.seen != -float("inf") and seen-self.seen >= cfg.DEMO_ABSENCE:
                self.reset(seen-cfg.DEMO_MAX_GAP)
            self.seen = seen
        elif now-self.seen >= cfg.DEMO_ABSENCE:
            if self.seen != -float("inf"):
                self.reset(now)
            return None

        f = face["analysis"] if ft is not None and face.get("observation_available") else {}
        p = pose["analysis"] if pt is not None and pose.get("observation_available") else {}
        generation = (face.get("analysis") or {}).get("generation") if ft is not None else None
        if generation is not None:
            if self.generation is not None and self.generation != generation:
                self.faces.clear()
                self.actions.clear()
                self.expression = self.neutral_since = None
            self.generation = generation

        pred = f.get("predicted_at")
        label = f.get("stable_expression")
        if not label or pred is None or pred <= self.after or not 0 <= now-pred <= cfg.DEMO_MAX_GAP:
            self.expression = None
        elif pred > self.last_prediction:
            if label != self.expression or pred-self.last_prediction > cfg.DEMO_MAX_GAP:
                self.expression, self.started = label,pred
            self.last_prediction = pred
            if pred-self.started+1e-6 >= cfg.DEMO_EXPRESSION_HOLD:
                self.faces[label] = pred

        # Dynamic actions use their onset, holds use the last supporting frame.
        # Never pair the display grace period with a new observation.
        times = p.get("action_times",{})
        for action,stamp in times.items():
            if stamp > self.after and 0 <= now-stamp <= cfg.DEMO_MAX_GAP:
                self.actions[action] = stamp

        neutral = ("neutral","静止")
        if (self.expression == neutral[0] and p.get("action") == neutral[1]
                and pt is not None and times.get(neutral[1]) == pt and pt > self.after):
            if self.neutral_since is None:
                self.neutral_since = max(self.started,pt)
            if min(pred,pt)-self.neutral_since+1e-6 >= cfg.DEMO_NEUTRAL_HOLD:
                self.latch(neutral)
        else:
            self.neutral_since = None

        candidates = []
        for pair in cfg.DEMO_TARGETS:
            expression,action = pair
            if pair == neutral or expression not in self.faces or action not in self.actions:
                continue
            a,b = self.faces[expression],self.actions[action]
            if abs(a-b) <= cfg.DEMO_WINDOW and now-max(a,b) <= cfg.DEMO_MAX_GAP:
                candidates.append((max(a,b),min(a,b),pair))
        if candidates:
            self.latch(max(candidates)[2])
        return self.match

    def latch(self, pair):
        if pair != self.match:
            self.match = pair
            self.faces.clear()
            self.actions.clear()
