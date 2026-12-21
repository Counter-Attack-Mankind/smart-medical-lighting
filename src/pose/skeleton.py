import numpy as np

COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
REGIONS = {
    "头部": [0, 2, 5, 7, 8], "左臂": [11, 13, 15], "右臂": [12, 14, 16],
    "躯干": [11, 12, 23, 24], "左腿": [23, 25, 27], "右腿": [24, 26, 28],
    "整体": COCO,
}


class Tracker:
    """Keep measured coordinates separate from temporary model input repairs."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.seen = np.full(33, -np.inf)
        self.saved = np.zeros((33, 3), np.float32)
        self.scale = None
        self.scale_at = -np.inf
        self.anchor = None

    def switched(self, t, x, valid, height):
        if not valid[[11, 12]].all():
            return False
        mid = x[11:13].mean(0)
        width = max(np.linalg.norm(x[11]-x[12]), height*0.08)
        old = self.anchor
        self.anchor = t, mid, width
        if old is None or t-old[0] > self.cfg["forget"]:
            return False
        _, center, size = old
        return (np.linalg.norm(mid-center) > max(width, size)*self.cfg["switch_distance"]
                or max(width/size, size/width) > self.cfg["switch_scale"])

    def estimate_scale(self, t, x, valid):
        def length(i, j, factor=1):
            return np.linalg.norm(x[i]-x[j])*factor if valid[i] and valid[j] else 0

        trunk = max(length(11, 23), length(12, 24))
        shoulders = length(11, 12, 1.2)
        size = max(trunk, shoulders)
        minimum = self.cfg["min_scale_px"]
        if t-self.scale_at > self.cfg["forget"]:
            self.scale = None
        if trunk < minimum:
            # A side view foreshortens shoulder width. Use independent segment lengths
            # as a lower bound so a near-profile turn does not amplify every speed.
            size = max(shoulders, length(7, 8, 2.6), length(2, 5, 6), length(23, 24, 1.8),
                       *(length(i, i+2, factor) for i, factor in
                         ((11, 1.7), (12, 1.7), (13, 1.9), (14, 1.9),
                          (23, 1.2), (24, 1.2), (25, 1.2), (26, 1.2))))
        if size >= minimum:
            if self.scale is None:
                self.scale = size
            else:
                gain = 1-np.exp(-(t-self.scale_at)/self.cfg["scale_tau"])
                self.scale += gain*(np.clip(size, self.scale*.7, self.scale*1.3)-self.scale)
            self.scale_at = t
        return self.scale

    def update(self, t, points, history):
        valid = points[:, 2] > 0
        expired = np.isfinite(self.seen) & (t-self.seen > self.cfg["forget"])
        if expired.any():
            self.saved[expired] = 0
            self.seen[expired] = -np.inf
            for _, joints in history:
                joints[expired[COCO]] = 0
        self.saved[valid] = points[valid]
        self.seen[valid] = t
        age = t-self.seen
        quality = self.saved[:, 2]*np.maximum(0, 1-age/self.cfg["unavailable"])
        self.regions = {k: (int(valid[ids].sum()), float(quality[ids].mean()))
                        for k, ids in REGIONS.items()}
        self.view = visibility(valid)
        repaired = self.saved.copy()
        repaired[:, 2] = quality
        repaired[age > self.cfg["hold"]] = 0
        return normalize(repaired)


def visibility(v):
    if v[[0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]].all():
        return "全身可见"
    if not v[COCO].any():
        return "—"
    if not v[[25, 26, 27, 28]].any():
        if v[[13, 14, 15, 16]].any():
            return "上半身可见" if v[11] and v[12] else "局部可见"
        if v[:11].any() and not v[23:25].any():
            return "头肩可见" if v[11:13].any() else "头部可见"
    return "局部可见"


def filter_points(raw, threshold):
    if raw is None:
        return np.zeros((33, 3), np.float32)
    points = raw[:, :3].copy()
    points[:, 2] = np.minimum(raw[:, 2], raw[:, 3])
    visible = np.isfinite(raw).all(1) & (points[:, 2] >= threshold)
    visible &= ((points[:, :2] >= 0) & (points[:, :2] <= 1)).all(1)
    points[~visible] = 0
    return points


def normalize(points):
    # PreNormalize2D(fix) + GenSkeFeat(j) on already image-relative x,y.
    joints = points[COCO].copy()
    valid = joints[:, 2] > 0.01
    joints[valid, :2] = joints[valid, :2] * 2 - 1
    joints[~valid, :2] = 0
    return joints


def uniform_indices(n):
    """PYSKL UniformSample test indices for one clip, p_interval=1."""
    if n == 100:
        return np.arange(100)
    rng = np.random.RandomState(255)
    rng.rand()  # ratio
    rng.randint(1)  # offset
    if n < 200:
        skip = np.zeros(101, dtype=int)
        skip[rng.choice(101, n-100, replace=False)] = 1
        return np.arange(100) + skip.cumsum()[:-1]
    edges = np.arange(101)*n//100
    return edges[:-1] + rng.randint(np.diff(edges))


def format_clip(history, window, gap):
    # Align to at least 100 time bins before sampling, avoiding short-clip wraparound.
    stamps = np.array([t for t, _ in history])
    n = max(100, len(stamps))
    grid = np.linspace(stamps[-1] - window, stamps[-1], n)[uniform_indices(n)]
    right = np.searchsorted(stamps, grid).clip(0, len(stamps)-1)
    left = (right - 1).clip(0)
    idx = np.where(abs(grid-stamps[left]) < abs(stamps[right]-grid), left, right)
    batch = np.zeros((1, 2, 100, 17, 3), np.float32)
    batch[0, 0] = np.stack([j for _, j in history])[idx]
    coverage = np.mean((abs(stamps[idx]-grid) <= gap) & (batch[0, 0, :, :, 2] > 0).any(1))
    return batch, coverage
