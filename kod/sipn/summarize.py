"""<klasör>/*.json -> ortalama ± std tablosu (Markdown). Yalnızca var olan JSON'ları okur.
Kullanım: summarize.py <klasör1> [<klasör2> ...]. Satır adı = dosya adı (_s<tohum> hariç)."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import glob, json, os, re
import numpy as np

rows = {}
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(f))
        rows.setdefault(re.sub(r"_s\d+$", "", os.path.basename(f)[:-5]), []).append(r)
order = list(rows)


def ms(v):
    v = np.array(v) * 100
    return f"{v.mean():.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:.2f}"


cols = [
    ("Temiz", lambda r: r["test_clean"]["fused"]),
    ("Sonda-img", lambda r: r["test_clean"]["img"]),
    ("Sonda-aud", lambda r: r["test_clean"]["aud"]),
    ("Ses gürültü 0.3", lambda r: r["test_aud_noise"]["0.3"]["fused"]),
    ("Ses gürültü 0.5", lambda r: r["test_aud_noise"]["0.5"]["fused"]),
    ("Görüntü gürültü 0.3", lambda r: r["test_img_noise"]["0.3"]["fused"]),
    ("Görüntü gürültü 0.5", lambda r: r["test_img_noise"]["0.5"]["fused"]),
    ("Ses yok", lambda r: r["test_drop_aud"]["fused"]),
    ("Görüntü yok", lambda r: r["test_drop_img"]["fused"]),
]
if all("test_img_blur" in r for rs in rows.values() for r in rs):  # final takımı: görülmeyen bozulmalar
    cols += [
        ("Bulanık 1", lambda r: r["test_img_blur"]["1.0"]["fused"]),
        ("Bulanık 2", lambda r: r["test_img_blur"]["2.0"]["fused"]),
        ("Görüntü pembe 0.3", lambda r: r["test_img_pink"]["0.3"]["fused"]),
        ("Görüntü pembe 0.5", lambda r: r["test_img_pink"]["0.5"]["fused"]),
        ("Ses pembe 0.3", lambda r: r["test_aud_pink"]["0.3"]["fused"]),
        ("Ses pembe 0.5", lambda r: r["test_aud_pink"]["0.5"]["fused"]),
    ]
    corr = [f for _, f in cols[3:]]  # sabit kopya; sütun kendini içermesin
    cols.append(("Bozulma ort.", lambda r: np.mean([f(r) for f in corr])))
print("| Yöntem | n | " + " | ".join(c for c, _ in cols) + " |")
print("|---|---|" + "---|" * len(cols))
for m in order:
    if m not in rows:
        continue
    rs = rows[m]
    print(f"| {m} | {len(rs)} | " + " | ".join(ms([f(r) for r in rs]) for _, f in cols) + " |")
print("\nDeğerler test doğruluğu (%), tohumlar üzerinden ortalama ± örneklem std. n = tohum sayısı.")
for m in order:
    if rows[m][0].get("test_mean_sigma"):
        for a in ("img", "aud"):
            s = np.array([r["test_mean_sigma"][a] for r in rows[m]])
            print(f"- {m} σ[{a}] bant ortalaması (düşük→yüksek frekans): " + ", ".join(f"{x:.3f}" for x in s.mean(0)))
for m in order:  # girdi gürültüsü: son epoch'un eğitim diyagnostiği (attn_in_pin: σ; attn_in_pin_eq: göreli genlik)
    if "in_img" in rows[m][0]["log"][-1]["diag"]:
        for a in ("img", "aud"):
            s = np.array([r["log"][-1]["diag"]["in_" + a]["sigma"] for r in rows[m]])
            print(f"- {m} girdi {a}, son epoch (düşük→yüksek frekans): " + ", ".join(f"{x:.3f}" for x in s.mean(0)))
for m in order:  # attn_in_adv_xm: modaliteler arası bütçe çarpanı beta (img, aud), sum = 2, 1 = eşit
    if "in_beta" in rows[m][0]["log"][-1]["diag"]:
        s = np.array([r["log"][-1]["diag"]["in_beta"]["sigma"] for r in rows[m]])
        print(f"- {m} beta (img, aud), son epoch: " + ", ".join(f"{x:.3f}" for x in s.mean(0)))
