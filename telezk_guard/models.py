"""Models. BatchNorm is replaced by GroupNorm so that every client update is a
pure parameter vector (no running statistics to aggregate or poison)."""
import torch
import torch.nn as nn


def _gn(c):
    return nn.GroupNorm(min(32, c // 4) if c >= 8 else 1, c)


# --------------------------------------------------------------------------- 2-D (CheXpert)
def resnet18_gn(num_classes=5, in_ch=1, pretrained=True):
    import torchvision
    m = torchvision.models.resnet18(weights=None, norm_layer=_gn)
    if pretrained:
        try:  # ImageNet conv weights (GN params keep default init); needs internet on Kaggle
            ref = torchvision.models.resnet18(weights="IMAGENET1K_V1").state_dict()
            own = m.state_dict()
            for k, v in ref.items():
                if k in own and own[k].shape == v.shape and "bn" not in k and "downsample.1" not in k:
                    own[k] = v
            m.load_state_dict(own)
            m.pretrained_loaded = True
        except Exception as e:  # offline
            print("[models] ImageNet weights unavailable -> random init:", repr(e)[:120])
            m.pretrained_loaded = False
    if in_ch == 1:  # average RGB filters into a single grey channel
        w = m.conv1.weight.data.mean(1, keepdim=True)
        m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        m.conv1.weight.data.copy_(w)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


class SmallCNN2d(nn.Module):  # for synthetic smoke tests
    def __init__(self, num_classes=5):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), _gn(16), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), _gn(32),
                               nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, num_classes))

    def forward(self, x):
        return self.f(x)


# --------------------------------------------------------------------------- 1-D (PTB-XL)
class Block1d(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False); self.n1 = _gn(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False); self.n2 = _gn(cout)
        self.sc = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), _gn(cout))
                   if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        o = torch.relu(self.n1(self.c1(x)))
        return torch.relu(self.n2(self.c2(o)) + self.sc(x))


class ResNet1d18(nn.Module):
    """ResNet-18 topology with 1-D kernels (k=7) for 12-lead ECG."""

    def __init__(self, num_classes=5, in_ch=12, width=64):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv1d(in_ch, w, 15, 2, 7, bias=False), _gn(w), nn.ReLU(), nn.MaxPool1d(3, 2, 1))
        cfg = [(w, w, 1), (w, w, 1), (w, 2 * w, 2), (2 * w, 2 * w, 1), (2 * w, 4 * w, 2), (4 * w, 4 * w, 1),
               (4 * w, 8 * w, 2), (8 * w, 8 * w, 1)]
        self.layers = nn.Sequential(*[Block1d(a, b, s) for a, b, s in cfg])
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(8 * w, num_classes))

    def forward(self, x):
        return self.head(self.layers(self.stem(x)))


def build_model(dataset: str, num_classes=5, pretrained=True):
    if dataset == "chexpert":
        return resnet18_gn(num_classes, pretrained=pretrained)
    if dataset == "ptbxl":
        return ResNet1d18(num_classes)
    if dataset == "synthetic_image":
        return SmallCNN2d(num_classes)
    if dataset.startswith("synthetic"):
        return ResNet1d18(num_classes, width=16)
    raise ValueError(dataset)
