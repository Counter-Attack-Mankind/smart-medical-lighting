"""Inference-only adaptation of PYSKL STGCN, unit_gcn, mstcn and GCNHead.
Copyright 2018-2019 Open-MMLab. Apache-2.0, see LICENSE-PYSKL.
"""
import torch
from torch import nn


class GraphConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        # adaptive='init': every stage has its own learned spatial graph.
        self.A = nn.Parameter(torch.empty(3, 17, 17))
        self.conv = nn.Conv2d(cin, 3 * cout, 1)
        self.bn = nn.BatchNorm2d(cout)
        self.down = nn.Identity() if cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1), nn.BatchNorm2d(cout))

    def forward(self, x):
        n, _, t, v = x.shape
        res = self.down(x)
        y = self.conv(x).view(n, 3, -1, t, v)
        y = torch.einsum("nkctv,kvw->nctw", y, self.A).contiguous()
        return torch.relu(self.bn(y) + res)


class TemporalConv(nn.Module):
    def __init__(self, cin, cout, stride, dilation=None):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, (3 if dilation else 1, 1),
                              stride=(stride, 1), padding=(dilation or 0, 0),
                              dilation=(dilation or 1, 1))
        self.bn = nn.Identity() if dilation else nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.bn(self.conv(x))


class MultiScale(nn.Module):
    def __init__(self, c, stride):
        super().__init__()
        self.branches = nn.ModuleList()
        for d in range(1, 6):
            width = c // 6 + (c % 6 if d == 1 else 0)
            op = (TemporalConv(width, width, stride, d) if d < 5 else
                  nn.MaxPool2d((3, 1), (stride, 1), (1, 0)))
            self.branches.append(nn.Sequential(nn.Conv2d(c, width, 1),
                                               nn.BatchNorm2d(width), nn.ReLU(), op))
        self.branches.append(nn.Conv2d(c, c // 6, 1, stride=(stride, 1)))
        self.transform = nn.Sequential(nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, c, 1))
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        return self.bn(self.transform(torch.cat([b(x) for b in self.branches], dim=1)))


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.gcn = GraphConv(cin, cout)
        self.tcn = MultiScale(cout, stride)
        self.residual = None if cin == 3 else (
            nn.Identity() if cin == cout else TemporalConv(cin, cout, stride))

    def forward(self, x):
        res = 0 if self.residual is None else self.residual(x)
        return torch.relu(self.tcn(self.gcn(x)) + res)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.data_bn = nn.BatchNorm1d(51)
        channels = [3] + [64] * 4 + [128] * 3 + [256] * 3
        self.gcn = nn.Sequential(*(Block(a, b, 2 if i in (5, 8) else 1)
                                   for i, (a, b) in enumerate(zip(channels, channels[1:]), 1)))

    def forward(self, x):
        n, m, t, v, c = x.shape
        x = self.data_bn(x.permute(0, 1, 3, 4, 2).contiguous().view(n*m, v*c, t))
        x = x.view(n*m, v, c, t).permute(0, 2, 3, 1).contiguous()
        return self.gcn(x).unflatten(0, (n, m))


class STGCNPlusPlus(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.cls_head = nn.Module()
        self.cls_head.fc_cls = nn.Linear(256, 120)

    def forward(self, x):
        n, m = x.shape[:2]
        y = self.backbone(x).flatten(0, 1)
        y = nn.functional.adaptive_avg_pool2d(y, 1).reshape(n, m, 256)
        return self.cls_head.fc_cls(y.mean(dim=1))


@torch.inference_mode()
def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = STGCNPlusPlus()
    if state.keys() != model.state_dict().keys():
        raise ValueError(f"权重键不匹配 {state.keys() ^ model.state_dict().keys()}")
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval().cuda()
    logits = model(torch.zeros(1, 2, 100, 17, 3, device="cuda"))
    if logits.shape != (1, 120) or not logits.isfinite().all():
        raise RuntimeError("ST-GCN++ 前向检查失败")
    print(f"ST-GCN++ strict=True | {len(state)} keys | {torch.cuda.get_device_name()} | {tuple(logits.shape)}")
    return model
