"""Girdi düzeyinde modalite kaldırma (--in_drop 0.15) etkisi: aynı tohumlarla eşli fark, %95 t-GA (4 sd), ham p, Holm.
Keşifsel analiz; aile = 3 veri seti x 4 yöntem x {Audio removed, Image removed, Mean} (45 test: VGG'de 3 yöntem) ayrı Holm.
Çıktı: result/indrop_esli.md, tex/tab_indrop_paired.tex"""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GAUSS = [("test_aud_noise", "0.3"), ("test_aud_noise", "0.5"), ("test_img_noise", "0.3"), ("test_img_noise", "0.5")]
UNSEEN = [("test_img_blur", "1.0"), ("test_img_blur", "2.0"), ("test_img_pink", "0.3"), ("test_img_pink", "0.5"),
          ("test_aud_pink", "0.3"), ("test_aud_pink", "0.5")]
DROP = [("test_drop_aud", None), ("test_drop_img", None)]
val = lambda r, k, l: (r[k][l] if l else r[k])["fused"]
mean12 = lambda r: np.mean([val(r, k, l) for k, l in GAUSS + DROP + UNSEEN])
aud_rm = lambda r: val(r, "test_drop_aud", None)
img_rm = lambda r: val(r, "test_drop_img", None)
unseen = lambda r: np.mean([val(r, k, l) for k, l in UNSEEN])
clean = lambda r: r["test_clean"]["fused"]
def load(d, m):
    n = 3 if d.endswith("vgg") else 5
    fs = [f"{ROOT}/result/{d}/{m}_s{s}.json" for s in range(n)]
    return [json.load(open(f)) for f in fs] if all(os.path.exists(f) for f in fs) else None


def holm(p):
    p = np.asarray(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, p[j] * (len(p) - i))); adj[j] = run
    return adj


rows = []
for ds, name in (("avmnist", "AV-MNIST"), ("cremad", "CREMA-D"), ("ave", "AVE"), ("vgg", "VGGSound-30")):
    for m in ("attn_none", "attn_in_rand", "attn_in_adv_xm", "attn_in_rsn"):
        a, b = load(f"indrop_{ds}", m), load(f"final_{ds}", m)
        if a is None or b is None:
            continue
        for lab, f in (("Clean", clean), ("Audio removed", aud_rm), ("Image removed", img_rm), ("Unseen", unseen), ("Mean", mean12)):
            d = np.array([f(x) - f(y) for x, y in zip(a, b)]) * 100
            se = d.std(ddof=1) / np.sqrt(5); h = stats.t.ppf(0.975, 4) * se
            p = stats.ttest_1samp(d, 0).pvalue
            rows.append((ds, m, lab, d.mean(), d.mean() - h, d.mean() + h, p))
fam = [i for i, r in enumerate(rows) if r[2] in ("Audio removed", "Image removed", "Mean")]
adj = holm([rows[i][6] for i in fam])
ph = {i: adj[k] for k, i in enumerate(fam)}
out = ["| Dataset | Method | Outcome | Δ (drop − no drop) [95% CI] | p raw | p Holm ({n} tests: Audio removed, Image removed, Mean) |".format(n=len(fam)), "|---|---|---|---|---|---|"]
for i, (ds, m, lab, mu, lo, hi, p) in enumerate(rows):
    out.append(f"| {ds} | {m} | {lab} | {mu:+.2f} [{lo:+.2f}, {hi:+.2f}] | {p:.4f} | {ph[i]:.3f} |" if i in ph else
               f"| {ds} | {m} | {lab} | {mu:+.2f} [{lo:+.2f}, {hi:+.2f}] | {p:.4f} | – |")
open(f"{ROOT}/result/indrop_esli.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))

# yöntem karşılaştırması, her ikisi in_drop ile (ortalama)
for ds in ("avmnist", "cremad", "ave", "vgg"):
    for A, B in (("attn_in_adv_xm", "attn_in_rand"), ("attn_in_rand", "attn_none"), ("attn_in_rsn", "attn_in_rand")):
        a, b = load(f"indrop_{ds}", A), load(f"indrop_{ds}", B)
        if a is None or b is None:
            continue
        d = np.array([mean12(x) - mean12(y) for x, y in zip(a, b)]) * 100
        h = stats.t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(5)
        print(ds, A, "-", B, "(in_drop) mean12:", f"{d.mean():+.2f} [{d.mean()-h:+.2f}, {d.mean()+h:+.2f}] p={stats.ttest_1samp(d,0).pvalue:.4f}")
