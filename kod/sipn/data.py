"""AV-MNIST yükleyici.

MultiBench datasets/avmnist/get_data.py ile aynı dosya düzenini ve bölmeyi izler
(okunan kaynak: raw.githubusercontent.com/pliang279/MultiBench/main/datasets/avmnist/get_data.py,
27 Kasım 2026):
  <data_dir>/image/{train,test}_data.npy, <data_dir>/audio/{train,test}_data.npy,
  <data_dir>/{train,test}_labels.npy
  görüntü /255 -> (N,1,28,28); ses /255 -> (N,1,112,112)
  train = ilk 55000, valid = son 5000 (train dosyasından), test = 10000.
Veriler tek seferde GPU'ya alınır (L40S, 46 GB).
"""
import os
import numpy as np
import torch


def _load(data_dir, split):
    img = np.load(os.path.join(data_dir, "image", f"{split}_data.npy")).astype(np.float32) / 255.0
    aud = np.load(os.path.join(data_dir, "audio", f"{split}_data.npy")).astype(np.float32) / 255.0
    lab = np.load(os.path.join(data_dir, f"{split}_labels.npy")).astype(np.int64)
    img = img.reshape(len(img), 1, 28, 28)
    aud = aud.reshape(len(aud), 1, 112, 112)
    return img, aud, lab


def load_avmnist(data_dir, device):
    tr_i, tr_a, tr_y = _load(data_dir, "train")
    te_i, te_a, te_y = _load(data_dir, "test")
    t = lambda x: torch.from_numpy(x).to(device)
    return {
        "train": (t(tr_i[:55000]), t(tr_a[:55000]), t(tr_y[:55000])),
        "valid": (t(tr_i[55000:]), t(tr_a[55000:]), t(tr_y[55000:])),
        "test": (t(te_i), t(te_a), t(te_y)),
    }


def load_cremad(data_dir, device, store="gpu"):
    """prep_cremad.py çıktısını yükler. Kareler uint8 (N,3,224,224,3), spektrogram float16 (N,257,188).
    store="cpu": kareler ve spektrogramlar CPU belleğinde kalır (büyük veri: VGGSound-30), etiketler GPU'da; batches() yığını GPU'ya taşır."""
    dev = "cpu" if store == "cpu" else device
    fr = torch.from_numpy(np.load(os.path.join(data_dir, "frames.npy"))).to(dev)
    sp = torch.from_numpy(np.load(os.path.join(data_dir, "audio_spec.npy"))).to(dev)
    y = torch.from_numpy(np.load(os.path.join(data_dir, "labels.npy"))).to(device)
    s = torch.from_numpy(np.load(os.path.join(data_dir, "split.npy"))).to(device)
    sc = s.cpu() if store == "cpu" else s
    return {k: (fr[sc == v], sp[sc == v], y[s == v]) for k, v in (("train", 0), ("valid", 1), ("test", 2))}


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def cremad_inputs(frames, spec, train):
    """Ham batch -> model girdisi.
    Eğitim: 3 kareden rastgele biri, örnek başına yatay çevirme, batch başına tek bir
    RandomResizedCrop (ölçek 0.08-1, OGM-GE varsayılan ölçek aralığı; örnek başına değil).
    Değerlendirme: ortadaki kare (t=1 sn), kırpma yok."""
    b = frames.shape[0]
    idx = torch.randint(0, 3, (b,), device=frames.device) if train else torch.ones(b, dtype=torch.long, device=frames.device)
    img = frames[torch.arange(b, device=frames.device), idx].permute(0, 3, 1, 2).float() / 255.0
    if train:
        flip = torch.rand(b, device=img.device) < 0.5
        img = torch.where(flip[:, None, None, None], img.flip(3), img)
        area = 224 * 224 * float(torch.empty(1).uniform_(0.08, 1.0))
        ar = float(torch.exp(torch.empty(1).uniform_(np.log(3 / 4), np.log(4 / 3))))
        w = int(min(224, round((area * ar) ** 0.5))); h = int(min(224, round((area / ar) ** 0.5)))
        y0 = int(torch.randint(0, 224 - h + 1, (1,))); x0 = int(torch.randint(0, 224 - w + 1, (1,)))
        img = torch.nn.functional.interpolate(img[:, :, y0:y0 + h, x0:x0 + w], size=(224, 224), mode="bilinear", align_corners=False)
    img = (img - _MEAN.to(img.device)) / _STD.to(img.device)
    return img, spec.float().unsqueeze(1)


def batches(split, batch_size, shuffle, generator=None):
    img, aud, lab = split
    n = len(lab)
    idx = torch.randperm(n, device=lab.device, generator=generator) if shuffle else torch.arange(n, device=lab.device)
    for s in range(0, n, batch_size):
        j = idx[s:s + batch_size]
        if img.device != lab.device:  # CPU'da saklanan büyük veri
            jc = j.cpu()
            yield img[jc].to(lab.device, non_blocking=True), aud[jc].to(lab.device, non_blocking=True), lab[j]
        else:
            yield img[j], aud[j], lab[j]
