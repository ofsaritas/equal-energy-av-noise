"""Veri yapısı analizi: modalite başına 4 radyal banttaki sinyal gücü ve test bozulmalarının bant enerjisi.
Kullanım: spectrum.py <avmnist|cremad> <veri_klasoru> [örnek_sayısı=1000]
Girdiler, modelin gördüğü biçimde hazırlanır (CREMA-D: cremad_inputs, değerlendirme modu). Eğitim kümesinin ilk n örneği
(sinyal gücü) ve test kümesinin ilk n örneği (bozulmalar) kullanılır. GPU kullanmaz.
Çıktılar (bant düşük -> yüksek frekans):
  katsayı payı n_k/N; güç payı P_k/sum P; yoğunluk = güç payı / katsayı payı (>1: banttaki katsayı başına güç ortalamadan yüksek)
  DC hariç güç payı (ortalama bileşen çıkarılınca)
  bozulma enerji payı: (x_bozuk - x) farkının bantlara dağılımı
"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import os
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import radial_bands
from data import cremad_inputs
from train import gauss_blur, pink_noise

K = 4
ds, root = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000


def load(split_id):
    if ds == "avmnist":
        name = "train" if split_id == 0 else "test"
        img = np.load(os.path.join(root, "image", f"{name}_data.npy"), mmap_mode="r")[:n].astype(np.float32) / 255.0
        aud = np.load(os.path.join(root, "audio", f"{name}_data.npy"), mmap_mode="r")[:n].astype(np.float32) / 255.0
        return torch.from_numpy(img.reshape(-1, 1, 28, 28)), torch.from_numpy(aud.reshape(-1, 1, 112, 112))
    s = np.load(os.path.join(root, "split.npy"))
    idx = np.where(s == split_id)[0][:n]
    fr = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(root, "frames.npy"), mmap_mode="r")[idx]))
    sp = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(root, "audio_spec.npy"), mmap_mode="r")[idx]))
    return cremad_inputs(fr, sp, False)


def band_energy(x):
    """(b,c,H,W) -> (b,K) bant enerjisi (rfft2 ortho, kanal toplamı)."""
    H, W = x.shape[-2:]
    bands = radial_bands(H, W, K, "cpu").flatten()
    pw = torch.fft.rfft2(x.double(), norm="ortho").abs().pow(2).sum(1).flatten(1)
    return torch.zeros(x.shape[0], K, dtype=torch.float64).index_add_(1, bands, pw)


def frac(x):
    H, W = x.shape[-2:]
    c = torch.bincount(radial_bands(H, W, K, "cpu").flatten(), minlength=K).double()
    return c / c.sum()


def share(e):
    return (e / e.sum(1, keepdim=True)).mean(0)


fmt = lambda v: ", ".join(f"{float(x):.4f}" for x in v)
x_tr = dict(zip(("img", "aud"), load(0)))
print(f"## {ds}: eğitim kümesinin ilk {len(x_tr['img'])} örneği\n")
for a, x in x_tr.items():
    f, p = frac(x), share(band_energy(x))
    p0 = share(band_energy(x - x.mean(dim=(2, 3), keepdim=True)))
    print(f"- {a} {tuple(x.shape[1:])}: katsayı payı [{fmt(f)}]; güç payı [{fmt(p)}]; yoğunluk [{fmt(p / f)}]; "
          f"DC hariç güç payı [{fmt(p0)}]; DC hariç yoğunluk [{fmt(p0 / f)}]")

x_te = dict(zip(("img", "aud"), load(2 if ds == "cremad" else 1)))
g = torch.Generator().manual_seed(1234)
print(f"\n## {ds}: test bozulmalarının enerji payı (x_bozuk - x), test kümesinin ilk {len(x_te['img'])} örneği\n")
for a, x in x_te.items():
    cors = {"gauss 0.3": lambda x: x + 0.3 * torch.randn(x.shape, generator=g),
            "pembe 0.3": lambda x: x + 0.3 * pink_noise(x.shape, g, "cpu")}
    if a == "img":
        cors.update({"bulanık 1": lambda x: gauss_blur(x, 1.0 * x.shape[-1] / 28),
                     "bulanık 2": lambda x: gauss_blur(x, 2.0 * x.shape[-1] / 28)})
    for c, fn in cors.items():
        print(f"- {a} {c}: [{fmt(share(band_energy(fn(x) - x)))}]")
