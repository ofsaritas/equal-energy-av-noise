"""Doğrulayıcı koşu (seed 200-209) istatistiği — PROTOCOL_LOCK §2, §3, §5. Kullanım: python -I kod/sipn/confirm_v2_stats.py
Çıktı: result/confirm_v2_sonuc.md, result/confirm_v2_ozet.json.
Birincil sonlanım: 12-koşul ortalaması (paired.py tanımı), test gürültüsü kapalı. Eşli (aynı seed), %95 GA (t, n-1), ham p, Holm (veri seti başına 6 test:
{saeen_static, saeen_dynamic} x {ex_rand, ex_rsn, ex_spec}), paired dz, TOST ±1.0 puan (iki tek yönlü eşli t; ±0.5 ve ±2.0 duyarlılık).
Temiz doğruluk kaybı: yöntem − kontrol farkı ve ortalama farkın ≥ −1.0 olup olmadığı. n < 10 ise 'düşük güç' notu basılır.
Seed kümesi her çift için iki yöntemin ortak seed'leridir (seed sayısı sonuca göre seçilmez; yalnız tamamlanan koşular)."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import json, os, itertools
import numpy as np
from scipy import stats

SEEDS = range(200, 210)
DATASETS = [("avmnist", "AV-MNIST"), ("cremad", "CREMA-D"), ("ave", "AVE")]
METHODS = ["ex_rand", "ex_rsn", "ex_spec", "ex_low", "saeen_static", "saeen_dynamic", "saeen_shuffle",
           "ascn_lin", "ascn_const", "ascn_inv", "xm_full", "xm_mod", "xm_rev", "ex_dc", "ex_lowac", "ex_high", "ex_nolow"]
FAMILY = [(a, b) for a in ("saeen_static", "saeen_dynamic") for b in ("ex_rand", "ex_rsn", "ex_spec")]
SECOND = [("ex_rsn", "ex_rand"), ("ex_spec", "ex_rand"), ("saeen_static", "saeen_shuffle"), ("saeen_dynamic", "saeen_shuffle"), ("saeen_dynamic", "saeen_static"), ("saeen_static", "ex_low"), ("saeen_dynamic", "ex_low")]
EQ = 1.0
# İkinci aile (ASCN / Cross-Modal; PROTOCOL_LOCK 2 Aralık kaydı): veri seti başına Holm
FAMILY2 = [("ascn_lin", "ascn_const"), ("ascn_lin", "ascn_inv"), ("ascn_lin", "ex_rsn"), ("ascn_lin", "saeen_static"),
           ("xm_full", "saeen_static"), ("xm_full", "xm_mod"), ("xm_full", "xm_rev"), ("xm_full", "ex_rsn")]
# Mekanizma ailesi (nedensel müdahale): bant/DC dağılımı kontrolleri, referans ex_rand
FAMILY3 = [(a, "ex_rand") for a in ("ex_dc", "ex_lowac", "ex_low", "ex_high", "ex_nolow")]


def corr(r):
    v = [r["test_aud_noise"][k]["fused"] for k in ("0.3", "0.5")] + [r["test_img_noise"][k]["fused"] for k in ("0.3", "0.5")]
    v += [r["test_drop_aud"]["fused"], r["test_drop_img"]["fused"]]
    v += [r["test_img_blur"][k]["fused"] for k in ("1.0", "2.0")]
    v += [r[t][k]["fused"] for t in ("test_img_pink", "test_aud_pink") for k in ("0.3", "0.5")]
    return float(np.mean(v)) * 100


def load(ds):
    R = {}
    for m in METHODS:
        for s in SEEDS:
            f = f"result/v2_{ds}/{m}_s{s}.json"
            if os.path.exists(f):
                R.setdefault(m, {})[s] = json.load(open(f))
    return R


def tost(d, bound):
    n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    if se == 0: return float("nan")
    p_lo = 1 - stats.t.cdf((d.mean() + bound) / se, n - 1)   # H0: diff <= -bound
    p_hi = stats.t.cdf((d.mean() - bound) / se, n - 1)       # H0: diff >= +bound
    return max(p_lo, p_hi)


def paired(R, a, b, f):
    seeds = sorted(set(R.get(a, {})) & set(R.get(b, {})))
    if len(seeds) < 3: return None
    x = np.array([f(R[a][s]) for s in seeds]); y = np.array([f(R[b][s]) for s in seeds]); d = x - y
    n = len(d); sd = d.std(ddof=1); half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return {"n": n, "mean": d.mean(), "lo": d.mean() - half, "hi": d.mean() + half, "pos": int((d > 0).sum()),
            "p": stats.ttest_rel(x, y).pvalue, "dz": d.mean() / sd if sd > 0 else float("nan"),
            "tost1": tost(d, EQ), "tost05": tost(d, 0.5), "tost2": tost(d, 2.0), "d": d.tolist()}


def holm(ps):
    ps = np.array(ps); order = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, ps[j] * (len(ps) - i))); adj[j] = run
    return adj


md = ["# Doğrulayıcı koşular (seed 200–209) — AV-MNIST, CREMA-D, AVE\n",
      "Etiket: CONFIRMATORY (önceden kilitli protokol, `ai_md/PROTOCOL_LOCK.md`), **ancak test kümeleri makalede zaten görüldü → bu sonuçlar bağımsız doğrulama değil, benchmark/keşif niteliğindedir.** Fark = yüzde puan, eşli (aynı seed). Birincil: 12-koşul ortalaması, test gürültüsü kapalı.\n",
      "CREMA-D bölmesi konuşmacı bağımsız değildir (`04_VERI_DENETIMI.md`).\n"]
summary = {}
passes = {"saeen_static": [], "saeen_dynamic": []}
for ds, name in DATASETS:
    R = load(ds)
    md.append(f"\n## {name}\n")
    if not R:
        md.append("NOT_RUN (sonuç dosyası yok)."); summary[ds] = "NOT_RUN"; continue
    md += ["| yöntem | n | temiz | 12-koşul ort. |", "|---|---|---|---|"]
    for m in METHODS:
        if m not in R: md.append(f"| {m} | 0 | NOT_RUN | |"); continue
        cl = np.array([r["test_clean"]["fused"] * 100 for r in R[m].values()]); co = np.array([corr(r) for r in R[m].values()])
        sd = lambda v: v.std(ddof=1) if len(v) > 1 else float("nan")
        md.append(f"| {m} | {len(cl)} | {cl.mean():.2f} ± {sd(cl):.2f} | {co.mean():.2f} ± {sd(co):.2f} |")
    rows = [(a, b, paired(R, a, b, corr), paired(R, a, b, lambda r: r["test_clean"]["fused"] * 100)) for a, b in FAMILY]
    rows = [r for r in rows if r[2] is not None]
    adj = holm([r[2]["p"] for r in rows]) if rows else []
    md += [f"\n### Birincil aile (12-koşul ort.; Holm m = {len(rows)})\n",
           "| karşılaştırma | n | fark | %95 GA | pozitif seed | dz | p (ham) | p (Holm) | TOST ±1.0 | TOST ±0.5 | TOST ±2.0 | temiz fark [GA] | temiz kaybı ≤1? |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    S = {}
    for (a, b, c, cl), q in zip(rows, adj):
        okclean = cl["mean"] >= -1.0
        md.append(f"| {a} − {b} | {c['n']} | {c['mean']:+.2f} | [{c['lo']:+.2f}, {c['hi']:+.2f}] | {c['pos']}/{c['n']} | {c['dz']:+.2f} | {c['p']:.4f} | {q:.4f} | {c['tost1']:.4f} | {c['tost05']:.4f} | {c['tost2']:.4f} | {cl['mean']:+.2f} [{cl['lo']:+.2f}, {cl['hi']:+.2f}] | {'evet' if okclean else 'HAYIR'} |")
        S[f"{a}-{b}"] = {"corr": {k: v for k, v in c.items() if k != "d"}, "holm": float(q), "clean": {k: v for k, v in cl.items() if k != "d"}}
    for a in passes:
        ok = all((f"{a}-{b}" in S and S[f"{a}-{b}"]["holm"] < 0.05 and S[f"{a}-{b}"]["corr"]["mean"] > 0 and S[f"{a}-{b}"]["clean"]["mean"] >= -1.0) for b in ("ex_rand", "ex_rsn"))
        passes[a].append((name, ok))
    for title, fam in (("İkinci aile: ASCN ve Cross-Modal (Holm)", FAMILY2), ("Mekanizma ailesi: bant/DC müdahaleleri − ex_rand (Holm)", FAMILY3)):
        rr2 = [(x, y, paired(R, x, y, corr), paired(R, x, y, lambda r: r["test_clean"]["fused"] * 100)) for x, y in fam]
        rr2 = [r for r in rr2 if r[2] is not None]
        if not rr2:
            md.append(f"\n### {title}\nNOT_RUN (yeterli koşu yok)."); continue
        adj2 = holm([r[2]["p"] for r in rr2])
        md += [f"\n### {title}; m = {len(rr2)}\n", "| karşılaştırma | n | fark | %95 GA | pozitif seed | dz | p (ham) | p (Holm) | temiz fark |", "|---|---|---|---|---|---|---|---|---|"]
        for (x, y, c, cl), q in zip(rr2, adj2):
            md.append(f"| {x} − {y} | {c['n']} | {c['mean']:+.2f} | [{c['lo']:+.2f}, {c['hi']:+.2f}] | {c['pos']}/{c['n']} | {c['dz']:+.2f} | {c['p']:.4f} | {q:.4f} | {cl['mean']:+.2f} |")
            S[f"{x}-{y}"] = {"corr": {k: v for k, v in c.items() if k != "d"}, "holm": float(q), "family": title}
    md += ["\n### İkincil karşılaştırmalar (Holm yok; keşif)\n", "| karşılaştırma | n | fark | %95 GA | ham p | temiz fark |", "|---|---|---|---|---|---|"]
    for a, b in SECOND:
        c = paired(R, a, b, corr); cl = paired(R, a, b, lambda r: r["test_clean"]["fused"] * 100)
        if c: md.append(f"| {a} − {b} | {c['n']} | {c['mean']:+.2f} | [{c['lo']:+.2f}, {c['hi']:+.2f}] | {c['p']:.4f} | {cl['mean']:+.2f} |")
    # test-zamanı olmayan, eğitim-içi band duyarlılığı (kalibrasyon altkümesinde ölçülen CE artışı; 4 radyal bant, 0 = en düşük)
    md += ["\n### Bant duyarlılığı S (nat; kalibrasyon alt kümesi, eğitim içi; ilk ölçüm = warm-up sonrası, son ölçüm = eğitim sonuna en yakın)\n", "| yöntem | mod | ölçüm | S bant 0..3 (seed ortalaması) |", "|---|---|---|---|"]
    for m in ("saeen_static", "saeen_dynamic"):
        for a_ in ("img", "aud"):
            for which, idx in (("ilk", 0), ("son", -1)):
                vals = [[e for e in r["log"] if "S" in e][idx]["S"][a_] for r in R.get(m, {}).values() if any("S" in e for e in r["log"])]
                if vals:
                    mm = np.mean(vals, axis=0)
                    md.append(f"| {m} | {a_} | {which} | {', '.join(f'{v:+.4f}' for v in mm)} |")
    nmin = min(len(R[m]) for m in R)
    if nmin < 10: md.append(f"\n**Düşük güç / eksik koşu:** en az tamamlanan yöntem n = {nmin} (hedef 10). 5 seed'de iki yönlü eşli permütasyonun alt sınırı p = 0.0625.")
    S["_means"] = {m: {"n": len(R[m]), "clean": float(np.mean([r["test_clean"]["fused"] * 100 for r in R[m].values()])),
                       "clean_sd": float(np.std([r["test_clean"]["fused"] * 100 for r in R[m].values()], ddof=1)) if len(R[m]) > 1 else float("nan"),
                       "corr": float(np.mean([corr(r) for r in R[m].values()])),
                       "corr_sd": float(np.std([corr(r) for r in R[m].values()], ddof=1)) if len(R[m]) > 1 else float("nan")} for m in R}
    S["_secondary"] = {}
    for a_, b_ in SECOND:
        c_ = paired(R, a_, b_, corr)
        if c_:
            S["_secondary"][f"{a_}-{b_}"] = {k: v for k, v in c_.items() if k != "d"}
    summary[ds] = S
md.append("\n## Önceden ilan edilen karar kuralı (PROTOCOL_LOCK §5)\n")
md.append("SAEEN varyantı, Holm sonrası ≥ 2 veri setinde ex_rand **ve** ex_rsn'i birincil sonlanımda (pozitif fark, Holm p < 0.05) ve temiz kayıp ≤ 1 puanla geçerse katkı merkezine alınır; aksi hâlde kontrollü olumsuz sonuç olarak raporlanır.\n")
for a, lst in passes.items():
    md.append(f"- {a}: " + ", ".join(f"{n}: {'GEÇTİ' if ok else 'geçmedi'}" for n, ok in lst) + f" → geçilen veri seti sayısı {sum(ok for _, ok in lst)} (kural ≥ 2)")
json.dump(summary, open("result/confirm_v2_ozet.json", "w", encoding="utf-8"), indent=1, default=float)
open("result/confirm_v2_sonuc.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
