"""result/ altındaki JSON ve spektrum dosyalarından tex/tab_*.tex üretir. Makaledeki sayılar elle yazılmaz.
Kullanım: make_tables.py   (proje kökünden)
Üretilenler: tab_main_<ds>, tab_paired_corr, tab_paired_clean, tab_spectrum, tab_band_<ds>, tab_indrop_<ds>
Eksik JSON'u olan yöntem/çift atlanır; bu yüzden deneyler bitmeden çalıştırılırsa tablolar kısmi olur.
Holm ailesi (önceden belirlendi, 30 Kasım 2026): PAIRS x {temiz, bozulma ort.}, veri seti başına.
"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import glob, json, os, re
import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tex")
DS = {"avmnist": "AV-MNIST", "cremad": "CREMA-D", "ave": "AVE", "vgg": "VGGSound-30"}
SEEDS = range(5)
ROWS = [("Late fusion", ["none", "gauss", "moddrop", "ogmge", "tempo_fwd", "pini", "sipn"]),
        ("Attention fusion", ["attn_none", "attn_drop", "attn_gauss", "attn_pin"]),
        ("Attention fusion, input noise", ["attn_in_gauss", "attn_in_rand", "attn_in_pin", "attn_in_pin_eq", "attn_in_adv_eq",
                                           "attn_in_adv_xm", "attn_in_fix_low", "attn_in_fix_xm", "attn_in_spec", "attn_in_rsn", "attn_in_rwn"])]
PAIRS = [("attn_in_rand", "attn_in_pin_eq"), ("attn_in_rand", "attn_in_pin"), ("attn_in_pin_eq", "attn_in_pin"),
         ("attn_in_rand", "attn_none"), ("attn_in_rand", "none"), ("attn_in_rand", "ogmge"),
         ("attn_in_adv_eq", "attn_in_rand"), ("attn_in_adv_xm", "attn_in_rand"), ("attn_in_adv_eq", "attn_in_pin_eq"),
         ("attn_in_adv_xm", "attn_in_fix_xm"), ("attn_in_adv_xm", "attn_in_fix_low"), ("attn_in_adv_xm", "attn_in_spec"),
         ("attn_in_fix_xm", "attn_in_rand"), ("attn_in_fix_low", "attn_in_rand"), ("attn_in_spec", "attn_in_rand")]
PAIRS_NEW = [("attn_in_rsn", "attn_in_rand"), ("attn_in_rwn", "attn_in_rand"), ("attn_in_rsn", "attn_in_adv_xm"), ("attn_in_rwn", "attn_in_rsn")]  # 30 Kasım 2026, sonuçlardan önce; AYRI Holm ailesi
GAUSS = [("test_aud_noise", "0.3"), ("test_aud_noise", "0.5"), ("test_img_noise", "0.3"), ("test_img_noise", "0.5")]
UNSEEN = [("test_img_blur", "1.0"), ("test_img_blur", "2.0"), ("test_img_pink", "0.3"), ("test_img_pink", "0.5"),
          ("test_aud_pink", "0.3"), ("test_aud_pink", "0.5")]
DROP = [("test_drop_aud", None), ("test_drop_img", None)]


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_paper import NAMES  # makaledeki adlar


def tt(name):
    return r"\texttt{" + NAMES.get(name, name).replace("_", r"\_") + "}"


def load(d, m, seeds=None):
    if seeds is None:  # VGGSound-30: 3 tohum
        seeds = range(3) if d.endswith("vgg") else SEEDS
    fs = [f"{d}/{m}_s{s}.json" for s in seeds]
    return [json.load(open(f)) for f in fs] if all(os.path.exists(f) for f in fs) else None


def val(r, k, l):
    return (r[k][l] if l else r[k])["fused"]


clean = lambda r: r["test_clean"]["fused"]
grp = lambda keys: (lambda r: np.mean([val(r, k, l) for k, l in keys]))
corr = grp(GAUSS + DROP + UNSEEN)
COLS = [("Clean", clean), ("Gaussian", grp(GAUSS)), ("Unseen", grp(UNSEEN)), ("Removal", grp(DROP)), ("Mean", corr)]


def ms(v):
    v = np.array(v) * 100
    return f"{v.mean():.2f}$\\pm${v.std(ddof=1):.2f}"


def write(name, text):
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("yazıldı", name)


def holm(p):
    p = np.asarray(p)
    adj, run = np.empty_like(p), 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, p[j] * (len(p) - i)))
        adj[j] = run
    return adj


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ---- ana tablo
for ds, title in DS.items():
    d = f"{ROOT}/result/final_{ds}"
    data = {m: load(d, m) for _, ms_ in ROWS for m in ms_}
    avail = {m: [np.mean([f(r) for r in rs]) for _, f in COLS] for m, rs in data.items() if rs}
    best = [max(v[i] for v in avail.values()) for i in range(len(COLS))]
    L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", "Method & " + " & ".join(c for c, _ in COLS) + r" \\", r"\midrule"]
    for gname, names in ROWS:
        L.append(r"\multicolumn{6}{@{}l}{\emph{" + gname + r"}} \\")
        for m in names:
            if not data[m]:
                continue
            cells = []
            for i, (_, f) in enumerate(COLS):
                s = ms([f(r) for r in data[m]])
                cells.append(r"\textbf{" + s + "}" if abs(avail[m][i] - best[i]) < 1e-12 else s)
            L.append(tt(m) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(f"tab_main_{ds}.tex", "\n".join(L) + "\n")

# ---- eşli karşılaştırmalar (Holm ailesi: veri seti başına tüm satırlar)
res = {}
for ds in DS:
    d = f"{ROOT}/result/final_{ds}"
    rows = []
    for a, b in PAIRS:
        ra, rb = load(d, a), load(d, b)
        if not (ra and rb):
            continue
        for mname, f in (("corr", corr), ("clean", clean)):
            x = np.array([f(r) for r in ra]) * 100
            y = np.array([f(r) for r in rb]) * 100
            diff = x - y
            half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            rows.append(dict(a=a, b=b, m=mname, d=diff.mean(), lo=diff.mean() - half, hi=diff.mean() + half,
                             pos=int((diff > 0).sum()), p=stats.ttest_rel(x, y).pvalue))
    for r, q in zip(rows, holm([r["p"] for r in rows]) if rows else []):
        r["ph"] = q
    res[ds] = rows
json.dump(res, open(os.path.join(ROOT, "result", "final_esli_holm.json"), "w"), indent=1)
for mname, fname in (("corr", "tab_paired_corr.tex"), ("clean", "tab_paired_clean.tex")):
    L = [r"\begin{tabular}{@{}l" + "cc" * len(DS) + r"@{}}", r"\toprule",
         r"Comparison (A $-$ B) & " + " & ".join(r"\multicolumn{2}{c}{" + t + "}" for t in DS.values()) + r" \\",
         " & ".join([""] + [r"$\Delta$ [95\,\% CI] & $p_{\mathrm{Holm}}$"] * len(DS)) + r" \\", r"\midrule"]
    for a, b in PAIRS:
        cells = []
        for ds in DS:
            r = next((r for r in res[ds] if r["a"] == a and r["b"] == b and r["m"] == mname), None)
            cells += ([f"{r['d']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]", fmt_p(r["ph"])] if r else ["--", "--"])
        L.append(f"{tt(a)} $-$ {tt(b)} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(fname, "\n".join(L) + "\n")

# ---- yeni yöntemler (rsn/rwn): ayrı Holm ailesi = PAIRS_NEW x {bozulma ort., temiz}; "Unseen" yalnızca betimleyici
unseen_f = grp(UNSEEN)
resn = {}
for ds in DS:
    d = f"{ROOT}/result/final_{ds}"
    rows = []
    for a, b in PAIRS_NEW:
        ra, rb = load(d, a), load(d, b)
        if not (ra and rb):
            continue
        row = dict(a=a, b=b)
        for mname, f in (("corr", corr), ("clean", clean), ("unseen", unseen_f)):
            x = np.array([f(r) for r in ra]) * 100
            y = np.array([f(r) for r in rb]) * 100
            diff = x - y
            half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            row[mname] = dict(d=diff.mean(), lo=diff.mean() - half, hi=diff.mean() + half, p=stats.ttest_rel(x, y).pvalue)
        rows.append(row)
    fam = [(i, m) for i in range(len(rows)) for m in ("corr", "clean")]
    adj = holm([rows[i][m]["p"] for i, m in fam]) if fam else []
    for (i, m), q in zip(fam, adj):
        rows[i][m]["ph"] = q
    resn[ds] = rows
json.dump(resn, open(os.path.join(ROOT, "result", "new_method_esli_holm.json"), "w"), indent=1)
if any(resn.values()):
    for mname, fname in (("corr", "tab_new_corr.tex"), ("unseen", "tab_new_unseen.tex"), ("clean", "tab_new_clean.tex")):
        hdr = r"$\Delta$ [95\,\% CI] & $p_{\mathrm{Holm}}$" if mname != "unseen" else r"$\Delta$ [95\,\% CI] & raw $p$"
        L = [r"\begin{tabular}{@{}l" + "cc" * len(DS) + r"@{}}", r"\toprule",
             r"Comparison (A $-$ B) & " + " & ".join(r"\multicolumn{2}{c}{" + t + "}" for t in DS.values()) + r" \\",
             " & ".join([""] + [hdr] * len(DS)) + r" \\", r"\midrule"]
        for a, b in PAIRS_NEW:
            cells = []
            for ds in DS:
                r = next((r for r in resn[ds] if r["a"] == a and r["b"] == b), None)
                if r:
                    q = r[mname]
                    cells += [f"{q['d']:+.2f} [{q['lo']:+.2f}, {q['hi']:+.2f}]", fmt_p(q["ph"] if "ph" in q else q["p"])]
                else:
                    cells += ["--", "--"]
            L.append(f"{tt(a)} $-$ {tt(b)} & " + " & ".join(cells) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        write(fname, chr(10).join(L) + chr(10))

# ---- spektrum (spectrum.py çıktıları)
vec = lambda s: [float(x) for x in s.split(",")]
L = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule", r"Dataset & Quantity & Band 1 & Band 2 & Band 3 & Band 4 \\", r"\midrule"]
for ds, title in DS.items():
    path = f"{ROOT}/result/spektrum_{ds}.md"
    if not os.path.exists(path):
        continue
    txt = open(path, encoding="utf-8").read()
    mm = re.search(r"- img \([^)]*\): katsayı payı \[([^\]]*)\]; güç payı \[([^\]]*)\]", txt)
    ma = re.search(r"- aud \([^)]*\): katsayı payı \[([^\]]*)\]; güç payı \[([^\]]*)\]", txt)
    cells = lambda v: " & ".join(f"{x:.3f}" for x in vec(v))
    L.append(f"{title} & coefficient share & {cells(mm.group(1))} \\\\")
    L.append(f" & image power share & {cells(mm.group(2))} \\\\")
    L.append(f" & audio power share & {cells(ma.group(2))} \\\\")
    sec = txt.split("test bozulmalarının")[1]
    for mod, name, key in (("img", "image blur $\\sigma{=}2$", "bulanık 2"), ("img", "image pink noise", "pembe 0.3"),
                           ("aud", "audio pink noise", "pembe 0.3"), ("img", "image Gaussian noise", "gauss 0.3")):
        m = re.search(rf"- {mod} {re.escape(key)}: \[([^\]]*)\]", sec)
        L.append(f" & {name} (energy share) & {cells(m.group(1))} \\\\")
    L.append(r"\midrule")
L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
write("tab_spectrum.tex", "\n".join(L) + "\n")

# ---- bant duyarlılığı (result/band_<ds>, 3 tohum; eps = 1.0): temiz doğruluk - bant gürültülü doğruluk
for ds in DS:
    d = f"{ROOT}/result/band_{ds}" if ds != "vgg" else f"{ROOT}/result/final_vgg"  # VGG: bant sonuçları ana koşulardan (3 tohum)
    names = ["none", "attn_none", "attn_in_rand", "attn_in_pin_eq", "attn_in_adv_xm", "attn_in_rsn", "attn_in_rwn"]
    L = [r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule", r"& \multicolumn{4}{c}{Noise on image, band} & \multicolumn{4}{c}{Noise on audio, band} \\",
         r"Method & 1 & 2 & 3 & 4 & 1 & 2 & 3 & 4 \\", r"\midrule"]
    any_row = False
    for m in names:
        rs = load(d, m, range(3))
        if not rs:
            continue
        any_row = True
        cells = []
        for a in ("img", "aud"):
            for b in range(4):
                v = [clean(r) - r["test_band_noise"]["1.0"][a][str(b)]["fused"] for r in rs]
                cells.append(f"{np.mean(v) * 100:.1f}")
        L.append(tt(m) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    if any_row:
        write(f"tab_band_{ds}.tex", "\n".join(L) + "\n")

# ---- girdi düzeyinde modalite kaldırma (result/indrop_<ds>, 5 tohum) ve aynı tohumlarla final_ sonuçları
for ds in DS:
    L = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule", r"Method & Train drop & Clean & Audio removed & Image removed & Unseen & Mean \\", r"\midrule"]
    any_row = False
    for m in ["attn_none", "attn_in_rand", "attn_in_adv_xm", "attn_in_rsn"]:
        for tag, d in (("no", f"{ROOT}/result/final_{ds}"), ("yes", f"{ROOT}/result/indrop_{ds}")):
            rs = load(d, m)
            if not rs:
                continue
            any_row = True
            cells = [ms([f(r) for r in rs]) for f in (clean, lambda r: val(r, "test_drop_aud", None), lambda r: val(r, "test_drop_img", None),
                                                       grp(UNSEEN), corr)]
            L.append(f"{tt(m)} & {tag} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    if any_row:
        write(f"tab_indrop_{ds}.tex", "\n".join(L) + "\n")
