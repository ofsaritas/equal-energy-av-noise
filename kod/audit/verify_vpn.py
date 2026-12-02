"""Resmî-ayar VPN deneyinin ham JSON'lardan bağımsız denetimi: koşu sayısı, args (epoch, lr, seed, tek kod özeti), ortalamalar ve
özet dosyası (result/vpn_resmi_ozet.json) ile uyum. Çalıştırma: python -I kod/audit/verify_vpn.py -> result/audit/verify_vpn.md"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import json, os, collections
import numpy as np

CFG = [(d, n, s) for d in ("fashion", "cifar10") for n in ("dnn3", "resnet18") for s in ("A", "B")]
M = ("base", "randpix", "vpn", "match")
oz = json.load(open("result/vpn_resmi_ozet.json"))
bad, hashes, rows = [], collections.Counter(), []
for d, n, s in CFG:
    key = f"{d}_{n}_{s}"
    for m in M:
        vals, ratios = [], []
        for seed in range(5):
            f = f"result/vpn_resmi/{key}/{m}_s{seed}.json"
            if not os.path.exists(f): bad.append("EKSİK " + f); continue
            r = json.load(open(f)); hashes[r["code_sha256_16"]] += 1
            a = r["args"]
            if a.get("setting") != s or a.get("base") != n or a.get("dataset") != d or a.get("method") != m or r["seed"] != seed:
                bad.append(f"{f}: args uyuşmuyor")
            want_ep = 200 if s == "A" else (40 if n == "dnn3" else 100)
            if r["epochs"] != want_ep or abs(r["lr"] - (0.1 if s == "A" else 0.001)) > 1e-12: bad.append(f"{f}: epochs/lr {r['epochs']}/{r['lr']}")
            vals.append(100 * r["test_off"]); ratios.append(100 * r["noise_ratio_last"])
        if len(vals) == 5:
            ref = oz[key]["methods"][m]["test_off"]["mean"]
            ok = abs(ref - np.mean(vals)) < 1e-6
            if not ok: bad.append(f"özet uyuşmuyor {key} {m}")
            rows.append(f"| {key} | {m} | {np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f} | {np.mean(ratios):.2f} | {ref:.2f} | {'evet' if ok else 'HAYIR'} |")
out = ["# Resmî-ayar VPN: bağımsız denetim\n", f"- Bulunan koşu: {sum(hashes.values())} / 160; sorun sayısı: **{len(bad)}**; kod özeti dağılımı: {dict(hashes)}",
       "- Eşleşme: A = resmî kod varsayılanları (SGD lr 0.1, 200 epoch), B = makale metni (lr 1e-3, 40 epoch DNN3 / 100 epoch ResNet18). Bizim sapmalarımız: yeniden yazılmış kod (kopya değil), doğrulama bölümü ayrıldı, makale tablosundaki baz değerler yeniden üretilmedi.",
       "", "| düzenek | yöntem | test (gürültü kapalı) ort ± sd | gürültü/girdi son epoch (%) | özet dosyası ort | uyum |", "|---|---|---|---|---|---|"] + rows + [f"\nSonuç: sorun sayısı {len(bad)}."] + [f"  - {b}" for b in bad[:20]]
os.makedirs("result/audit", exist_ok=True)
open("result/audit/verify_vpn.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out[:8]), "\n...", "\n".join(out[-4:]))
