"""Keşifsel: yeni yöntem - rastgele gürültü farkının veri setleri üzerinden ters-varyans ağırlıklı birleştirilmesi (sabit etkili); her veri setinde tohum-eşli fark.
Veri setleri bağımsız; bu bir ön kayıtlı test değildir. Çıktı: result/new_method_meta.md"""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy import stats
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GAUSS = [("test_aud_noise", "0.3"), ("test_aud_noise", "0.5"), ("test_img_noise", "0.3"), ("test_img_noise", "0.5")]
UNSEEN = [("test_img_blur", "1.0"), ("test_img_blur", "2.0"), ("test_img_pink", "0.3"), ("test_img_pink", "0.5"), ("test_aud_pink", "0.3"), ("test_aud_pink", "0.5")]
DROP = [("test_drop_aud", None), ("test_drop_img", None)]
val = lambda r, k, l: (r[k][l] if l else r[k])["fused"]
f_corr = lambda r: np.mean([val(r, k, l) for k, l in GAUSS + DROP + UNSEEN])
f_unseen = lambda r: np.mean([val(r, k, l) for k, l in UNSEEN])
f_clean = lambda r: r["test_clean"]["fused"]
DS = ["avmnist", "cremad", "ave", "vgg"]
def load(ds, m):
    n = 3 if ds == "vgg" else 5
    return [json.load(open(f"{ROOT}/result/final_{ds}/{m}_s{s}.json")) for s in range(n)]
out = ["| A - B | outcome | per-dataset Δ (AV-MNIST, CREMA-D, AVE, VGG-30) | pooled Δ [95% CI] | z p |", "|---|---|---|---|---|"]
for A, B in (("attn_in_rsn", "attn_in_rand"), ("attn_in_rwn", "attn_in_rand"), ("attn_in_adv_xm", "attn_in_rand"), ("attn_in_pin_eq", "attn_in_rand")):
    for name, f in (("corruption mean", f_corr), ("unseen", f_unseen), ("clean", f_clean)):
        ds_, ws, ms = [], [], []
        for ds in DS:
            try:
                a, b = load(ds, A), load(ds, B)
            except FileNotFoundError:
                continue
            d = np.array([f(x) - f(y) for x, y in zip(a, b)]) * 100
            ms.append(d.mean()); ws.append(1.0 / (d.var(ddof=1) / len(d))); ds_.append(f"{d.mean():+.2f}")
        ms, ws = np.array(ms), np.array(ws)
        est = (ms * ws).sum() / ws.sum(); se = 1 / np.sqrt(ws.sum())
        out.append(f"| {A} - {B} | {name} | {', '.join(ds_)} | {est:+.2f} [{est-1.96*se:+.2f}, {est+1.96*se:+.2f}] | {2*(1-stats.norm.cdf(abs(est/se))):.4f} |")
open(f"{ROOT}/result/new_method_meta.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
