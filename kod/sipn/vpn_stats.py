"""π-noise deneyi istatistikleri (ön kayıt: ai_md/vpn_deneyi_onkayit.md). Veri seti başına Holm ailesi 11 test:
{vpn-attn_none, vpn-vpnmatch, vpneq-rand2, rand2-attn_none} x {temiz, bozulma ort.} (test gürültüsü kapalı)
+ {vpn-attn_none, vpn-vpnmatch, vpneq-rand2} temiz (test gürültüsü açık; attn_none'da gürültü yok).
Çıktı: result/vpn_sonuc.md"""
import json, os, sys
import numpy as np
from scipy import stats
sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CORR = [("test_aud_noise", "0.3"), ("test_aud_noise", "0.5"), ("test_img_noise", "0.3"), ("test_img_noise", "0.5"),
        ("test_img_blur", "1.0"), ("test_img_blur", "2.0"), ("test_img_pink", "0.3"), ("test_img_pink", "0.5"),
        ("test_aud_pink", "0.3"), ("test_aud_pink", "0.5"), ("test_drop_aud", None), ("test_drop_img", None)]
val = lambda r, k, l: (r[k][l] if l else r[k])["fused"]
clean = lambda r: r["test_clean"]["fused"] * 100
corr = lambda r: np.mean([val(r, k, l) for k, l in CORR]) * 100
on_clean = lambda r: (r["on"]["test_clean"]["fused"] if "on" in r else r["test_clean"]["fused"]) * 100
on_corr = lambda r: np.mean([val(r["on"] if "on" in r else r, k, l) for k, l in CORR]) * 100


def load(ds, m):
    d = f"{ROOT}/result/final_{ds}" if m.startswith("attn") else f"{ROOT}/result/vpn_{ds}"
    fs = [f"{d}/{m}_s{s}.json" for s in range(5)]
    return [json.load(open(f)) for f in fs] if all(os.path.exists(f) for f in fs) else None


def holm(p):
    p = np.asarray(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, p[j] * (len(p) - i))); adj[j] = run
    return adj


out = []
for ds in ("avmnist", "ave", "cremad"):
    M = {m: load(ds, m) for m in ("attn_none", "attn_in_rand", "vpn", "vpneq", "rand2", "vpnmatch")}
    if any(v is None for v in M.values()):
        continue
    out += [f"\n## {ds}", "", "| yöntem | temiz (kapalı) | bozulma ort. (kapalı) | temiz (açık) | bozulma ort. (açık) | gürültü/sinyal img, aud | yalnız-gürültü: doğru koşul / yanlış koşulla uyum (şans) |",
            "|---|---|---|---|---|---|---|"]
    for m, rs in M.items():
        f = lambda g: f"{np.mean([g(r) for r in rs]):.2f} ± {np.std([g(r) for r in rs], ddof=1):.2f}"
        nz = leak = "–"
        if not m.startswith("attn"):
            es = [r["log"][r["best_epoch"]] for r in rs]
            nz = ", ".join(f"{np.mean([e['noise_rms'][a] / e['x_rms'][a] for e in es]):.4f}" for a in ("img", "aud"))
            if rs[0].get("noise_only"):
                q = [r["noise_only"] for r in rs]
                leak = f"{100*np.mean([x['acc_cond_true'] for x in q]):.1f} / {100*np.mean([x['pred_equals_wrong_cond'] for x in q]):.1f} ({100*q[0]['chance']:.1f})"
        on = (f(on_clean), f(on_corr)) if not m.startswith("attn") else ("–", "–")
        out.append(f"| {m} | {f(clean)} | {f(corr)} | {on[0]} | {on[1]} | {nz} | {leak} |")
    tests = []
    for a, b in (("vpn", "attn_none"), ("vpn", "vpnmatch"), ("vpneq", "rand2"), ("rand2", "attn_none")):
        tests += [(a, b, "temiz kapalı", clean), (a, b, "bozulma ort. kapalı", corr)]
    for a, b in (("vpn", "attn_none"), ("vpn", "vpnmatch"), ("vpneq", "rand2")):
        tests.append((a, b, "temiz açık", on_clean))
    res = []
    for a, b, name, g in tests:
        d = np.array([g(x) - g(y) for x, y in zip(M[a], M[b])])
        h = stats.t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(5)
        p = stats.ttest_1samp(d, 0).pvalue if d.std() > 0 else 1.0
        res.append((a, b, name, d.mean(), d.mean() - h, d.mean() + h, p))
    adj = holm([r[6] for r in res])
    out += ["", "| A − B | ölçüt | Δ [%95 GA] | Holm p |", "|---|---|---|---|"]
    out += [f"| {a} − {b} | {n} | {mu:+.2f} [{lo:+.2f}, {hi:+.2f}] | {q:.3f} |" for (a, b, n, mu, lo, hi, p), q in zip(res, adj)]
    out += ["", "Ek kontrol (rand2 aynı eğitim olmalı): rand2 − attn_in_rand temiz "
            f"{np.mean([clean(x) - clean(y) for x, y in zip(M['rand2'], M['attn_in_rand'])]):+.2f}, bozulma ort. "
            f"{np.mean([corr(x) - corr(y) for x, y in zip(M['rand2'], M['attn_in_rand'])]):+.2f}"]
open(f"{ROOT}/result/vpn_sonuc.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
