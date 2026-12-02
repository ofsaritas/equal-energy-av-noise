"""Bozulmaları spektral türe göre gruplar: beyaz (Gaussian), düşük frekanslı (pembe, bulanık; spectrum.py'ye göre enerjinin
%64-95'i en düşük bantta), modalite kaldırma. Kullanım: by_type.py <final klasörü> [yöntem ...]"""
import sys, json, os, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
T = {"beyaz (Gaussian)": [("test_aud_noise", "0.3"), ("test_aud_noise", "0.5"), ("test_img_noise", "0.3"), ("test_img_noise", "0.5")],
     "düşük frekanslı (pembe, bulanık)": [("test_img_pink", "0.3"), ("test_img_pink", "0.5"), ("test_aud_pink", "0.3"),
                                          ("test_aud_pink", "0.5"), ("test_img_blur", "1.0"), ("test_img_blur", "2.0")],
     "modalite kaldırma": [("test_drop_aud", None), ("test_drop_img", None)]}
d = sys.argv[1]
methods = sys.argv[2:] or ["attn_none", "attn_in_rand", "attn_in_pin_eq", "attn_in_adv_eq", "attn_in_adv_xm",
                           "attn_in_fix_low", "attn_in_fix_xm", "attn_in_spec"]
print("| Yöntem | n | " + " | ".join(T) + " |"); print("|---|---|" + "---|" * len(T))
for m in methods:
    fs = [f"{d}/{m}_s{s}.json" for s in range(5) if os.path.exists(f"{d}/{m}_s{s}.json")]
    if not fs:
        continue
    rs = [json.load(open(f)) for f in fs]
    cells = []
    for keys in T.values():
        v = [np.mean([(r[k][l] if l else r[k])["fused"] for k, l in keys]) for r in rs]
        cells.append(f"{100 * np.mean(v):.2f} ± {100 * np.std(v, ddof=1) if len(v) > 1 else 0:.2f}")
    print(f"| {m} | {len(rs)} | " + " | ".join(cells) + " |")
print("\nDeğerler test doğruluğu (%), grup içi testlerin ortalaması; tohumlar üzerinden ortalama ± örneklem std.")
