"""Bozulma-ailesi kontrastı (diğer AI önerisi 2; keşif; PROTOCOL_LOCK 3 Aralık 01:00 kaydı) ve DC/düşük-AC eşli kontrastı (öneri 3).
Çalıştırma: python -I kod/sipn/contrast_stats.py -> result/contrast_sonuc.md
Kontrast C(m1,m2) = [ort_{pembe koşulları}(m1-m2)] - [ort_{Gauss koşulları}(m1-m2)], seed başına; pembe = img_pink{.3,.5}+aud_pink{.3,.5};
Gauss = img_noise{.3,.5}+aud_noise{.3,.5}. Modalite ayrımı: yalnız görüntü koşulları ve yalnız ses koşulları. Eşli t, %95 GA, Holm (m=6).
Not: pembe ve Gauss std aynı olsa da gerçekleşen enerji ve etkin şiddet aynı değildir; DC etkisi ayrılamaz; sonuçlar keşiftir."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import json, os, math
import numpy as np
from scipy import stats

DS = ("avmnist", "ave", "cremad")
PAIRS = [("ex_rsn", "ex_rand"), ("saeen_dynamic", "ex_rsn")]
SEEDS = range(200, 210)


def conds(r, mod):
    p, g = [], []
    if mod in ("both", "img"):
        p += [r["test_img_pink"][k]["fused"] for k in ("0.3", "0.5")]; g += [r["test_img_noise"][k]["fused"] for k in ("0.3", "0.5")]
    if mod in ("both", "aud"):
        p += [r["test_aud_pink"][k]["fused"] for k in ("0.3", "0.5")]; g += [r["test_aud_noise"][k]["fused"] for k in ("0.3", "0.5")]
    return 100 * np.mean(p), 100 * np.mean(g)


def load(ds, m, s):
    return json.load(open(f"result/v2_{ds}/{m}_s{s}.json"))


def holm(ps):
    ps = np.array(ps); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, ps[j] * (len(ps) - i))); adj[j] = run
    return adj


def tstat(c):
    c = np.array(c); n = len(c); sd = c.std(ddof=1); hw = stats.t.ppf(.975, n - 1) * sd / math.sqrt(n)
    return c.mean(), c.mean() - hw, c.mean() + hw, stats.ttest_1samp(c, 0).pvalue, n


out = ["# Bozulma-ailesi kontrastı ve DC/düşük-AC kontrastı (KEŞİF)\n",
       "Tanım: C = (pembe farkı) − (Gauss farkı), puan; pozitif = ilk yöntemin avantajı pembe bozulmalarda daha büyük. Seed 200–209 (Katman 1). Eşli t, %95 GA; Holm m = 6 (2 karşılaştırma × 3 veri seti, `both` kontrastı üzerinde). Test kümeleri görüldü; pembe ve Gauss gerçekleşen enerji/etkin şiddet bakımından aynı değil; DC etkisini ayırmaz.\n",
       "| veri | karşılaştırma | pembe farkı | Gauss farkı | kontrast C [GA] (ham p) | Holm p | yalnız görüntü C | yalnız ses C |", "|---|---|---|---|---|---|---|---|"]
rows = []
for ds in DS:
    for a, b in PAIRS:
        res = {}
        for mod in ("both", "img", "aud"):
            P, G = [], []
            for s in SEEDS:
                ra, rb = load(ds, a, s), load(ds, b, s)
                pa, ga = conds(ra, mod); pb, gb = conds(rb, mod)
                P.append(pa - pb); G.append(ga - gb)
            res[mod] = (np.array(P), np.array(G), np.array(P) - np.array(G))
        rows.append((ds, a, b, res))
adj = holm([tstat(r[3]["both"][2])[3] for r in rows])
for (ds, a, b, res), q in zip(rows, adj):
    P, G, C = res["both"]
    m, lo, hi, p, n = tstat(C)
    ci = tstat(res["img"][2])[0]; ca = tstat(res["aud"][2])[0]
    out.append(f"| {ds} | {a} − {b} | {P.mean():+.2f} | {G.mean():+.2f} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] ({p:.3f}) | {q:.3f} | {ci:+.2f} | {ca:+.2f} |")
out += ["\nRed kuralı (kayıtlı): düzeltilmiş kontrast pozitif destek vermiyorsa ilgili veri setinde 'düşük frekans avantajı' iddiası kurulmaz; modalite yönleri ters ise ortak mekanizma iddiası kurulmaz."]

# öneri 3: ex_dc - ex_lowac (Katman 2; AV-MNIST, AVE; seed 200-204)
def corr(r):
    v = [r["test_aud_noise"][k]["fused"] for k in ("0.3", "0.5")] + [r["test_img_noise"][k]["fused"] for k in ("0.3", "0.5")]
    v += [r["test_drop_aud"]["fused"], r["test_drop_img"]["fused"]]
    v += [r["test_img_blur"][k]["fused"] for k in ("1.0", "2.0")]
    v += [r[t][k]["fused"] for t in ("test_img_pink", "test_aud_pink") for k in ("0.3", "0.5")]
    return 100 * np.mean(v)

out += ["\n## ex_dc − ex_lowac (Katman 2; seed 200–204; Holm m = 2)\n", "| veri | n | 12-koşul fark [GA] (ham p) | Holm p | temiz fark |", "|---|---|---|---|---|"]
t3 = []
for ds in ("avmnist", "ave"):
    seeds = [s for s in range(200, 205) if os.path.exists(f"result/v2_{ds}/ex_dc_s{s}.json") and os.path.exists(f"result/v2_{ds}/ex_lowac_s{s}.json")]
    if len(seeds) < 3:
        t3.append((ds, None)); continue
    d = np.array([corr(load(ds, "ex_dc", s)) - corr(load(ds, "ex_lowac", s)) for s in seeds])
    cl = np.array([100 * (load(ds, "ex_dc", s)["test_clean"]["fused"] - load(ds, "ex_lowac", s)["test_clean"]["fused"]) for s in seeds])
    t3.append((ds, (tstat(d), cl.mean())))
ps = [x[1][0][3] for x in t3 if x[1]]
adj3 = iter(holm(ps)) if ps else iter([])
for ds, v in t3:
    if v is None:
        out.append(f"| {ds} | <3 | NOT_RUN / henüz yok | | |"); continue
    (m, lo, hi, p, n), cl = v
    out.append(f"| {ds} | {n} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] ({p:.3f}) | {next(adj3):.3f} | {cl:+.2f} |")
js = {"rows": []}
for (ds, a_, b_, res), q in zip(rows, adj):
    P, G, C = res["both"]; m_, lo_, hi_, p_, n_ = tstat(C)
    js["rows"].append({"ds": ds, "a": a_, "b": b_, "pink": float(P.mean()), "gauss": float(G.mean()), "c": float(m_), "lo": float(lo_), "hi": float(hi_), "p": float(p_), "holm": float(q),
                       "c_img": float(tstat(res["img"][2])[0]), "c_aud": float(tstat(res["aud"][2])[0]), "n": int(n_)})
json.dump(js, open("result/contrast_ozet.json", "w", encoding="utf-8"), indent=1)
open("result/contrast_sonuc.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
