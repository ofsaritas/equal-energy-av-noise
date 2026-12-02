"""Girdi gürültüsü yöntemlerinin tohum bazında eşli karşılaştırması (temiz ve 12 bozulma testinin ortalaması).
Kullanım: paired.py <final klasörü>
Her karşılaştırma: ortalama fark, %95 güven aralığı (t, n-1 sd), eşli t p ve Holm düzeltmeli p.
Holm ailesi = bu dosyada o veri seti için yapılan bütün testler (çift × ölçüt). JSON'u eksik çift atlanır.
"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import json, os, numpy as np
from scipy import stats

d = sys.argv[1]
SEEDS = range(5)
PAIRS = [("attn_in_rand", "attn_in_pin_eq"), ("attn_in_rand", "attn_in_pin"), ("attn_in_pin_eq", "attn_in_pin"),
         ("attn_in_rand", "attn_none"), ("attn_in_rand", "none"), ("attn_in_rand", "ogmge"),
         ("attn_in_adv_eq", "attn_in_rand"), ("attn_in_adv_xm", "attn_in_rand"), ("attn_in_adv_eq", "attn_in_pin_eq")]


def corr(r):
    v = [r["test_aud_noise"][k]["fused"] for k in ("0.3", "0.5")] + [r["test_img_noise"][k]["fused"] for k in ("0.3", "0.5")]
    v += [r["test_drop_aud"]["fused"], r["test_drop_img"]["fused"]]
    v += [r["test_img_blur"][k]["fused"] for k in ("1.0", "2.0")]
    v += [r[t][k]["fused"] for t in ("test_img_pink", "test_aud_pink") for k in ("0.3", "0.5")]
    return np.mean(v)


METRICS = [("temiz", lambda r: r["test_clean"]["fused"]), ("bozulma ort.", corr)]
rows = []
for a, b in PAIRS:
    if not all(os.path.exists(f"{d}/{m}_s{s}.json") for m in (a, b) for s in SEEDS):
        continue
    for name, f in METRICS:
        x = np.array([f(json.load(open(f"{d}/{a}_s{s}.json"))) for s in SEEDS]) * 100
        y = np.array([f(json.load(open(f"{d}/{b}_s{s}.json"))) for s in SEEDS]) * 100
        diff = x - y
        half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
        rows.append([f"{a} − {b}", name, diff.mean(), diff.mean() - half, diff.mean() + half,
                     int((diff > 0).sum()), stats.ttest_rel(x, y).pvalue])

# Holm: p'ler küçükten büyüğe, p_(i) * (m - i + 1), monoton artan yapılır, 1 ile kırpılır.
p = np.array([r[-1] for r in rows])
order = np.argsort(p)
adj = np.empty_like(p)
run = 0.0
for i, j in enumerate(order):
    run = max(run, min(1.0, p[j] * (len(p) - i)))
    adj[j] = run

print(f"| Karşılaştırma | Ölçüt | Fark | %95 GA | Pozitif tohum | p | p (Holm, m = {len(p)}) |")
print("|---|---|---|---|---|---|---|")
for r, q in zip(rows, adj):
    print(f"| {r[0]} | {r[1]} | {r[2]:+.2f} | [{r[3]:+.2f}, {r[4]:+.2f}] | {r[5]}/{len(SEEDS)} | {r[6]:.4f} | {q:.4f} |")
print("\nFark = yüzde puan, tohum bazında eşli. Holm ailesi: bu tablodaki bütün satırlar.")
