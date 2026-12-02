"""CREMA-D için ResNet-18 tabanlı ses-görüntü füzyon modeli (sıfırdan eğitim).

FusionNet ile aynı arayüz: stem / head / cls / probe / noise.
stem = conv1..layer2 (128 kanal), head = layer3..layer4 + GAP (512).
Gürültü layer2 çıkışına eklenir (görüntü 128x28x28, ses 128x33x24).
OGM-GE de ResNet-18 kullanıyor (basic_model.py); backbone.py okunmadığı için
giriş katmanı ayrıntıları OGM-GE ile birebir aynı olmayabilir.
pretrained: "none" (sıfırdan), "img" (görüntü dalı ImageNet), "both" (ses dalı da ImageNet;
ses conv1 ağırlığı RGB kanallarının ortalaması). Ağırlık: torchvision ResNet18_Weights.IMAGENET1K_V1.
"""
import torch
import torch.nn as nn
import torchvision

D = 512
STEM_CH = 128


def _resnet(in_ch, pretrained=False):
    r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if in_ch != 3:
        w = r.conv1.weight.data.mean(1, keepdim=True) if pretrained else None
        r.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        if w is not None:
            r.conv1.weight.data.copy_(w)
    stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)
    return stem, nn.Sequential(r.layer3, r.layer4)


class _Head(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.body = body

    def forward(self, h):
        return self.body(h).mean(dim=(2, 3))


class CremadNet(nn.Module):
    def __init__(self, n_cls=6, pretrained="none"):
        super().__init__()
        si, hi = _resnet(3, pretrained in ("img", "both"))
        sa, ha = _resnet(1, pretrained == "both")
        self.stem = nn.ModuleDict({"img": si, "aud": sa})
        self.head = nn.ModuleDict({"img": _Head(hi), "aud": _Head(ha)})
        self.cls = nn.Linear(2 * D, n_cls)
        self.probe = nn.ModuleDict({"img": nn.Linear(D, n_cls), "aud": nn.Linear(D, n_cls)})
        self.noise = None

    def stems(self, img, aud):
        return {"img": self.stem["img"](img), "aud": self.stem["aud"](aud)}
