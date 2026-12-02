"""Doğrulayıcı koşuların (Katman 1) bağımsız denetimi: confirm_v2_stats.py'den bağımsız olarak ham JSON'lardan okur.
Kontroller: koşu sayısı, durum etiketi, args (epoch/bs/lr/opt), enerji oranı günlüğü, checkpoint varlığı, NaN, seed kümesi,
kod özeti dağılımı; iki karşılaştırmanın bağımsız yeniden hesabı ve özet JSON ile karşılaştırma.
Çalıştırma: python -I kod/audit/verify_confirm.py -> result/audit/verify_confirm.md"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import json, os, glob, math, collections
import numpy as np
from scipy import stats

M = ["ex_rand", "ex_rsn", "ex_spec", "ex_low", "saeen_static", "saeen_dynamic", "saeen_shuffle"]
D = {"avmnist": dict(epochs=30, bs=128, lr=0.001, opt="adam"), "ave": dict(epochs=50, bs=64, lr=0.001, opt="sgd", wd=0.0001, lr_step=35, pretrained="img"),
     "cremad": dict(epochs=50, bs=64, lr=0.001, opt="sgd", wd=0.0001, lr_step=35, pretrained="img")}
out = ["# Doğrulayıcı koşuların bağımsız denetimi (Katman 1)\n"]
bad = []
raw = {}
hashes = collections.Counter()
for ds, want in D.items():
    for m in M:
        for s in range(200, 210):
            f = f"result/v2_{ds}/{m}_s{s}.json"
            if not os.path.exists(f):
                bad.append(f"EKSİK {f}"); continue
            r = json.load(open(f))
            raw[(ds, m, s)] = r
            hashes[r["code_sha256_16"]] += 1
            if r["status"] != "CONFIRMATORY": bad.append(f"{f}: status {r['status']}")
            for k, v in want.items():
                if r["args"].get(k) != v: bad.append(f"{f}: args {k}={r['args'].get(k)} (beklenen {v})")
            if r["args"]["alpha"] != 0.5 or r["args"]["calib_n"] != 2048 or r["args"]["warm_frac"] != 0.1: bad.append(f"{f}: SAEEN ayarı")
            er = [e["energy_ratio_mean"][a] for e in r["log"] for a in ("img", "aud")]
            if max(abs(x - 1) for x in er) > 1e-3: bad.append(f"{f}: enerji oranı sapması {max(abs(x-1) for x in er)}")
            if not r.get("ckpt") or not os.path.exists(r["ckpt"]): bad.append(f"{f}: checkpoint yok")
            if any(isinstance(v, float) and math.isnan(v) for v in [r["test_clean"]["fused"], r["best_valid_fused"]]): bad.append(f"{f}: NaN")
            if len(r["log"]) != want["epochs"]: bad.append(f"{f}: {len(r['log'])} epoch günlüğü")
n = len(raw)
out.append(f"- Bulunan koşu: **{n} / 210**; sorun sayısı: **{len(bad)}**")
out.append(f"- Kod özeti dağılımı (code_sha256_16): {dict(hashes)}  (birden fazla özet = koşular sırasında kod değişti; PROTOCOL_LOCK'ta kayıtlı: checkpoint kaydı, enerji denetimi düzeltmesi)")
out += [f"  - {b}" for b in bad[:30]]


def corr(r):
    v = [r["test_aud_noise"][k]["fused"] for k in ("0.3", "0.5")] + [r["test_img_noise"][k]["fused"] for k in ("0.3", "0.5")]
    v += [r["test_drop_aud"]["fused"], r["test_drop_img"]["fused"]]
    v += [r["test_img_blur"][k]["fused"] for k in ("1.0", "2.0")]
    v += [r[t][k]["fused"] for t in ("test_img_pink", "test_aud_pink") for k in ("0.3", "0.5")]
    return 100 * sum(v) / len(v)


oz = json.load(open("result/confirm_v2_ozet.json"))
out += ["\n## Bağımsız yeniden hesap (ham JSON) ve özet dosyasıyla karşılaştırma\n", "| veri | karşılaştırma | ham fark | ham %95 GA | ham p | özet dosyası fark | uyum |", "|---|---|---|---|---|---|---|"]
for ds in D:
    for a, b in (("saeen_static", "ex_rand"), ("saeen_static", "ex_rsn"), ("saeen_dynamic", "ex_rsn"), ("saeen_static", "ex_spec")):
        x = np.array([corr(raw[(ds, a, s)]) for s in range(200, 210)]); y = np.array([corr(raw[(ds, b, s)]) for s in range(200, 210)])
        d = x - y; hw = stats.t.ppf(.975, 9) * d.std(ddof=1) / math.sqrt(10)
        p = stats.ttest_rel(x, y).pvalue
        ref = oz[ds][f"{a}-{b}"]["corr"]["mean"]
        ok = abs(ref - d.mean()) < 1e-9
        if not ok: bad.append(f"özet uyuşmuyor {ds} {a}-{b}")
        out.append(f"| {ds} | {a} − {b} | {d.mean():+.3f} | [{d.mean()-hw:+.2f}, {d.mean()+hw:+.2f}] | {p:.4f} | {ref:+.3f} | {'evet' if ok else 'HAYIR'} |")
# aynı seed'lerin gerçekten eşli olduğu (aynı model başlangıcı) kontrolü: seed başına başlangıç kaybı yakın mı
out.append("\n## Eşleştirme kontrolü\nAynı seed'de farklı yöntemlerin 0. epoch eğitim kaybı farkı (AV-MNIST; ilk epoch gürültü beyaz/benzer olduğundan yakın olmalı): " +
           ", ".join(f"s{s}: {abs(raw[('avmnist','ex_rand',s)]['log'][0]['train_loss']-raw[('avmnist','saeen_static',s)]['log'][0]['train_loss']):.3f}" for s in range(200, 205)))
out.append(f"\nSonuç: sorun sayısı {len(bad)}.")
os.makedirs("result/audit", exist_ok=True)
open("result/audit/verify_confirm.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
