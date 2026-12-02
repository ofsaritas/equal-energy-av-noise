"""Mevcut 'yaklaşık eşit enerji' gürültüsünün GERÇEK uzaydaki enerjisini ölçer (salt okunur denetim; mevcut kodu değiştirmez).
Hedef: delta'nın örnek-başı rms'i = s * rms(x). Ölçülen: rms(delta)/ (s*rms(x)), band enerji payları.
Kullanım: python -I kod/audit/energy_audit.py   -> result/audit/energy_audit.json ve .md"""
import json, math, os, sys
import torch
from unittest import mock

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "kod", "sipn"))
from models import BudgetSpectralNoise, radial_bands  # noqa: E402
from models_rsn import RandomSpectrumNoise  # noqa: E402

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
SHAPES = {"avmnist_img": (1, 28, 28), "avmnist_aud": (1, 112, 112), "cremad_img": (3, 224, 224),
          "cremad_aud": (1, 257, 188), "odd_33x31": (1, 33, 31)}
K, SMAX, B = 4, 1.0, 4096


def ratio_stats(noise_fn, shape, rule=None):
    c, h, w = shape
    x = torch.rand(B, c, h, w, device=dev)  # içerik rms'i ölçeklemeyi etkilemez (rms(x)'e göre ölçeklenir)
    with mock.patch('torch.rand', lambda *a, **k: torch.ones(*a, **k)):  # s=1 sabitlenir: örnek-başı oran doğrudan ölçülür
        out, _ = noise_fn(x)
    delta = out - x
    # s örnek-başı rastgele: ölçeği bilmek için noise_fn'in kullandığı s'yi yeniden üretmek yerine
    # sigma_max=1 ve s~U(0,1) olduğundan beklenen rms^2 oranı E[s^2]=1/3 ile karşılaştırılır
    r2 = (delta.pow(2).mean(dim=(1, 2, 3)) / x.pow(2).mean(dim=(1, 2, 3)))
    return r2.mean().item(), r2


res = {}
for name, shp in SHAPES.items():
    c, h, w = shp
    row = {}
    bud = BudgetSpectralNoise(K, SMAX, c, (h, w), rule="spec").to(dev)  # pi_k = sinyal gücü payı
    for lab, mod in (("budget_white(mix=1)", BudgetSpectralNoise(K, SMAX, c, (h, w), mix=1.0).to(dev)),
                     ("budget_low(mix=0)", BudgetSpectralNoise(K, SMAX, c, (h, w), rule="low", mix=0.0).to(dev)),
                     ("budget_spec(mix=0)", bud),
                     ("rsn_fft_dirichlet", RandomSpectrumNoise(K, SMAX, (h, w), "fft").to(dev))):
        m, r2 = ratio_stats(lambda z, mod=mod: mod(z), shp)
        # beklenen: (rms(delta)/rms(x))^2 = s^2 = 1
        row[lab] = {"mean_rel_energy": m, "p05": float(torch.quantile(r2, 0.05)),
                    "p95": float(torch.quantile(r2, 0.95))}
    n = torch.bincount(radial_bands(h, w, K, "cpu").flatten(), minlength=K).float()
    row["rfft_band_counts"] = n.tolist()
    res[name] = row

os.makedirs(os.path.join(ROOT, "result", "audit"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "result", "audit", "energy_audit.json"), "w"), indent=1)
lines = ["| girdi | yöntem | rms(δ)²/(s² rms(x)²) ortalama (1 = tam eşit) | %5 | %95 |", "|---|---|---|---|---|"]
for name, row in res.items():
    for lab, v in row.items():
        if lab == "rfft_band_counts":
            continue
        lines.append(f"| {name} | {lab} | {v['mean_rel_energy']:.4f} | {v['p05']:.3f} | {v['p95']:.3f} |")
open(os.path.join(ROOT, "result", "audit", "energy_audit.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
