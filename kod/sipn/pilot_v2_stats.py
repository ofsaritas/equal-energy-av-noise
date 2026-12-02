"""AV-MNIST PILOT (seed 100-102) özeti. Betimleyicidir: n=3, çıkarım testi yok; nihai istatistiğe girmez.
Kullanım: python -I kod/sipn/pilot_v2_stats.py  ->  result/pilot_v2_avmnist.md
12 koşul = paired.py'deki tanım (4 Gauss + 2 çıkarma + 6 görülmeyen)."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import json, os, numpy as np

D = "result/v2_avmnist"
SEEDS = (100, 101, 102)
METHODS = ["ex_rand", "ex_rsn", "ex_spec", "ex_low", "saeen_static", "saeen_dynamic", "saeen_shuffle"]


def corr(r):
    v = [r["test_aud_noise"][k]["fused"] for k in ("0.3", "0.5")] + [r["test_img_noise"][k]["fused"] for k in ("0.3", "0.5")]
    v += [r["test_drop_aud"]["fused"], r["test_drop_img"]["fused"]]
    v += [r["test_img_blur"][k]["fused"] for k in ("1.0", "2.0")]
    v += [r[t][k]["fused"] for t in ("test_img_pink", "test_aud_pink") for k in ("0.3", "0.5")]
    return float(np.mean(v)) * 100


R = {m: {s: json.load(open(f"{D}/{m}_s{s}.json")) for s in SEEDS if os.path.exists(f"{D}/{m}_s{s}.json")} for m in METHODS}
out = ["# AV-MNIST pilot (PILOT, seed 100-102, n=3; nihai istatistiğe girmez)\n",
       "Betimleyici özet; hipotez testi yok. Birincil sonlanım (PROTOCOL_LOCK §3) = 12 koşul ortalaması, test gürültüsü kapalı. Yüzde puan.\n",
       "| yöntem | n | temiz | 12-koşul ort. | tohum başına 12-koşul | enerji oranı (img/aud, son epoch) | probe sn | koşu sn |", "|---|---|---|---|---|---|---|---|"]
tab = {}
for m in METHODS:
    rs = R[m]
    if not rs:
        out.append(f"| {m} | 0 | NOT_RUN | | | | | |"); continue
    cl = np.array([r["test_clean"]["fused"] * 100 for r in rs.values()])
    co = np.array([corr(r) for r in rs.values()])
    tab[m] = {s: corr(r) for s, r in rs.items()}
    er = [(r["log"][-1]["energy_ratio_mean"]["img"], r["log"][-1]["energy_ratio_mean"]["aud"]) for r in rs.values()]
    out.append(f"| {m} | {len(rs)} | {cl.mean():.2f} ± {cl.std(ddof=1):.2f} | {co.mean():.2f} ± {co.std(ddof=1):.2f} | "
               f"{', '.join(f'{corr(r):.2f}' for r in rs.values())} | {np.mean([e[0] for e in er]):.5f} / {np.mean([e[1] for e in er]):.5f} | "
               f"{np.mean([r['probe_seconds'] for r in rs.values()]):.1f} | {np.mean([r['train_seconds'] for r in rs.values()]):.0f} |")

out += ["\n## Eşli fark (12-koşul ort., aynı seed), yöntem − ex_rand ve yöntem − ex_rsn (puan)\n",
        "| yöntem | − ex_rand (3 seed) | ort. | − ex_rsn (3 seed) | ort. |", "|---|---|---|---|---|"]
for m in METHODS:
    if m not in tab: continue
    row = [m]
    for b in ("ex_rand", "ex_rsn"):
        if b == m or b not in tab:
            row += ["—", "—"]; continue
        d = [tab[m][s] - tab[b][s] for s in SEEDS if s in tab[m] and s in tab[b]]
        row += [", ".join(f"{x:+.2f}" for x in d), f"{np.mean(d):+.2f}"]
    out.append("| " + " | ".join(row) + " |")

out += ["\n## SAEEN duyarlılık ve öğrenilen bant payı (son ölçüm)\n", "bant 0 = en düşük radyal bant ... 3 = en yüksek. S = ort. CE artışı (nat). π = bant başına enerji payı.\n",
        "| yöntem | seed | mod | S (bant 0..3) | π (bant 0..3) | beyaza düşme |", "|---|---|---|---|---|---|"]
for m in ("saeen_static", "saeen_dynamic", "saeen_shuffle"):
    for s, r in R[m].items():
        probes = [e for e in r["log"] if "S" in e]
        if not probes: continue
        e = probes[-1]
        for a in ("img", "aud"):
            out.append(f"| {m} | {s} | {a} | {', '.join(f'{v:.4f}' for v in e['S'][a])} | {', '.join(f'{v:.3f}' for v in r['log'][-1]['pi'][a])} | {e['fallback_white'][a]} |")

# beyaz enerji referansı (eski protokol, seed 0-4, KARŞILAŞTIRMA DEĞİL: farklı seed ve protokol)
ref = []
for name in ("attn_in_rand", "attn_in_rsn", "attn_in_spec", "attn_in_fix_low", "attn_none"):
    fs = [f"result/final_avmnist/{name}_s{s}.json" for s in range(5)]
    if all(os.path.exists(f) for f in fs):
        rr = [json.load(open(f)) for f in fs]
        ref.append(f"| {name} (eski, yaklaşık enerji, seed 0-4) | {np.mean([r['test_clean']['fused'] for r in rr]) * 100:.2f} | {np.mean([corr(r) for r in rr]):.2f} |")
out += ["\n## Bağlam: eski protokol (yaklaşık enerji; seed 0–4; farklı tohum, doğrudan karşılaştırma DEĞİL)\n", "| yöntem | temiz | 12-koşul ort. |", "|---|---|---|"] + ref
open("result/pilot_v2_avmnist.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
