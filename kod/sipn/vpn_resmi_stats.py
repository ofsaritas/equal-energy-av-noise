"""VPN yazarların düzeneğinde: ön kayıtlı istatistikler (ai_md/vpn_resmi_onkayit.md).
Her (veri seti, temel ağ, eğitim) için Holm ailesi 8 test: {vpn-base, vpn-match, match-base, randpix-base} x {kapalı, açık}.
Birincil: dnn3 + A. Çıktı: result/vpn_resmi_sonuc.md ve result/vpn_resmi_ozet.json"""
import json, os, sys
import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
METHODS = ("base", "randpix", "vpn", "match")
PAIRS = (("vpn", "base"), ("vpn", "match"), ("match", "base"), ("randpix", "base"))


def holm(p):
    p = np.asarray(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, p[j] * (len(p) - i)))
        adj[j] = run
    return adj


out, summary = [], {}
for ds in ("fashion", "cifar10"):
    for base, setting in (("dnn3", "A"), ("dnn3", "B"), ("resnet18", "A"), ("resnet18", "B")):
        d = f"{ROOT}/result/vpn_resmi/{ds}_{base}_{setting}"
        files = {m: [f"{d}/{m}_s{s}.json" for s in range(5)] for m in METHODS}
        if not all(os.path.exists(f) for fs in files.values() for f in fs):
            continue
        R = {m: [json.load(open(f)) for f in fs] for m, fs in files.items()}
        assert len({r["code_sha256_16"] for rs in R.values() for r in rs}) == 1, (ds, base, setting, "kod sürümü karışık")
        key = f"{ds}_{base}_{setting}"
        entry = summary[key] = {"methods": {}, "tests": []}
        out += [f"\n## {ds}, {base}, eğitim {setting}", "",
                "| yöntem | test, gürültü kapalı (%) | test, gürültü açık (%) | son epoch gürültü/sinyal (%) |", "|---|---|---|---|"]
        for m, rs in R.items():
            e = {k: [r[k] * 100 for r in rs] for k in ("test_off", "test_on", "noise_ratio_last")}
            entry["methods"][m] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                                       "min": float(min(v)), "max": float(max(v))} for k, v in e.items()}
            out.append("| %s | %.2f ± %.2f | %.2f ± %.2f | %.2f (%.2f - %.2f) |" % (
                m, np.mean(e["test_off"]), np.std(e["test_off"], ddof=1), np.mean(e["test_on"]), np.std(e["test_on"], ddof=1),
                np.mean(e["noise_ratio_last"]), min(e["noise_ratio_last"]), max(e["noise_ratio_last"])))
        leak = [r["leakage"] for r in R["vpn"]]
        entry["leakage"] = {k: float(np.mean([x[k] for x in leak]) * 100) for k in ("acc_cond_true", "pred_equals_wrong_cond", "chance")}
        entry["corr_sigma_pixel"] = float(np.mean([r["corr_sigma_pixel"] for r in R["vpn"]]))
        out += ["", "Yalnız gürültü: doğru koşulda doğruluk %.1f, yanlış koşulla uyum %.1f (şans %.1f). "
                "std haritası - piksel şiddeti korelasyonu (örnek içi, ortalama): %+.3f" % (
                    entry["leakage"]["acc_cond_true"], entry["leakage"]["pred_equals_wrong_cond"], entry["leakage"]["chance"],
                    entry["corr_sigma_pixel"])]
        res = []
        for a, b in PAIRS:
            for metric in ("test_off", "test_on"):
                diff = np.array([(x[metric] - y[metric]) * 100 for x, y in zip(R[a], R[b])])
                h = stats.t.ppf(0.975, 4) * diff.std(ddof=1) / np.sqrt(5)
                p = stats.ttest_1samp(diff, 0).pvalue if diff.std() > 0 else 1.0
                res.append((a, b, metric, float(diff.mean()), float(diff.mean() - h), float(diff.mean() + h), float(p)))
        adj = holm([r[-1] for r in res])
        out += ["", "| A − B | ölçüt | Δ [%95 GA] | p | Holm p |", "|---|---|---|---|---|"]
        for (a, b, metric, mu, lo, hi, p), q in zip(res, adj):
            name = "kapalı" if metric == "test_off" else "açık"
            out.append(f"| {a} − {b} | {name} | {mu:+.2f} [{lo:+.2f}, {hi:+.2f}] | {p:.4f} | {q:.4f} |")
            entry["tests"].append({"a": a, "b": b, "metric": metric, "d": mu, "lo": lo, "hi": hi, "p": p, "holm": float(q)})

open(f"{ROOT}/result/vpn_resmi_sonuc.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
json.dump(summary, open(f"{ROOT}/result/vpn_resmi_ozet.json", "w"), indent=1)
print("\n".join(out))
