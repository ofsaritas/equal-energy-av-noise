"""tex/main_template.tex ve tex/supplement_template.tex -> tex/main.tex, tex/supplement.tex.

Metindeki her SONUÇ sayısı «ifade» biçiminde yazılır ve burada result/ dosyalarından hesaplanır.
«ifade|eski» biçiminde, 'eski' önceki elle yazılmış metindeki değerdir; hesaplanan değerle uyuşmazsa
result/sayi_denetimi.md dosyasına yazılır (denetim). Protokol sabitleri (lr, epoch, örnek sayısı) şablonda
düz yazılır; check_settings() bunları koşuların JSON 'args' alanıyla karşılaştırır.
Ayrıca ana metnin küçük tablolarını üretir: tab_c_main, tab_c_pairs, tab_vpn, tab_vpn_pairs, tab_vpn_grid.

Kullanım (proje kökünden):  python -I kod/sipn/build_paper.py
Önce make_tables.py, make_figs.py, indrop_stats.py, new_meta.py, vpn_stats.py çalıştırılmış olmalı.
"""
import json, os, re, sys
import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TEX = os.path.join(ROOT, "tex")
A, C, E, V = "avmnist", "cremad", "ave", "vgg"
ALL = (A, C, E, V)
TITLE = {A: "AV-MNIST", C: "CREMA-D", E: "AVE", V: "VGGSound-30"}

# koddaki ad -> makaledeki ad (koddaki pini/sipn adları π-noise yöntemlerini UYGULAMAZ: KL önselli öğrenilen gürültü)
NAMES = {
    "none": "none", "gauss": "gauss", "moddrop": "moddrop", "ogmge": "ogmge", "tempo_fwd": "tempo_fwd",
    "pini": "feat_kl", "sipn": "feat_kl4",
    "attn_none": "attn_none", "attn_drop": "attn_drop", "attn_gauss": "attn_gauss", "attn_pin": "attn_kl",
    "attn_in_gauss": "in_fixed", "attn_in_rand": "in_rand", "attn_in_pin": "in_kl", "attn_in_pin_eq": "in_min",
    "attn_in_adv_eq": "in_max", "attn_in_adv_xm": "in_max_xm", "attn_in_fix_low": "in_fix_low",
    "attn_in_fix_xm": "in_fix_xm", "attn_in_spec": "in_spec", "attn_in_rsn": "in_rsn", "attn_in_rwn": "in_rwn",
}
LATE = ["none", "gauss", "moddrop", "ogmge", "tempo_fwd", "pini", "sipn"]
ATTN = ["attn_none", "attn_drop", "attn_gauss", "attn_pin"]
INPUT = ["attn_in_gauss", "attn_in_rand", "attn_in_pin", "attn_in_pin_eq", "attn_in_adv_eq", "attn_in_adv_xm",
         "attn_in_fix_low", "attn_in_fix_xm", "attn_in_spec", "attn_in_rsn", "attn_in_rwn"]
METHODS = LATE + ATTN + INPUT

GAUSS = [("test_aud_noise", "0.3"), ("test_aud_noise", "0.5"), ("test_img_noise", "0.3"), ("test_img_noise", "0.5")]
UNSEEN = [("test_img_blur", "1.0"), ("test_img_blur", "2.0"), ("test_img_pink", "0.3"), ("test_img_pink", "0.5"),
          ("test_aud_pink", "0.3"), ("test_aud_pink", "0.5")]
DROP = [("test_drop_aud", None), ("test_drop_img", None)]


def _val(r, k, l):
    return (r[k][l] if l else r[k])["fused"]


def _grp(keys):
    return lambda r: np.mean([_val(r, k, l) for k, l in keys])


COL = {"clean": lambda r: r["test_clean"]["fused"], "gauss": _grp(GAUSS), "unseen": _grp(UNSEEN), "removal": _grp(DROP),
       "corr": _grp(GAUSS + DROP + UNSEEN), "aud_rm": lambda r: r["test_drop_aud"]["fused"],
       "img_rm": lambda r: r["test_drop_img"]["fused"]}

_cache = {}


def runs(ds, meth, kind="final"):
    key = (ds, meth, kind)
    if key not in _cache:
        n = 3 if (ds == V or kind == "band") else 5
        fs = [f"{ROOT}/result/{kind}_{ds}/{meth}_s{s}.json" for s in range(n)]
        _cache[key] = [json.load(open(f)) for f in fs] if all(os.path.exists(f) for f in fs) else None
    if _cache[key] is None:
        raise KeyError(f"eksik koşu: {kind}_{ds}/{meth}")
    return _cache[key]


def has(ds, meth, kind="final"):
    try:
        runs(ds, meth, kind)
        return True
    except KeyError:
        return False


def arr(ds, meth, col="corr", kind="final"):
    return np.array([COL[col](r) for r in runs(ds, meth, kind)]) * 100


def fm(x, p=2):
    return f"{x:.{p}f}"


def fs(x, p=2):
    return f"{x:+.{p}f}"


def v(ds, meth, col="corr", p=2, kind="final"):
    return float(arr(ds, meth, col, kind).mean())


def m(ds, meth, col="corr", p=2, kind="final"):
    return fm(v(ds, meth, col, kind=kind), p)


def sd(ds, meth, col="corr", p=2, kind="final"):
    return fm(arr(ds, meth, col, kind).std(ddof=1), p)


def span(dss, meths, col="corr", p=2):
    x = [v(d, k, col) for d in ([dss] if isinstance(dss, str) else dss) for k in meths if has(d, k)]
    return f"{min(x):.{p}f}--{max(x):.{p}f}"


def paired(x, y):
    d = x - y
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(d=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h),
                p=float(stats.ttest_rel(x, y).pvalue), pos=int((d > 0).sum()), n=len(d))


def pr(ds, a, b, col="corr"):
    return paired(arr(ds, a, col), arr(ds, b, col))


def d(ds, a, b, col="corr", p=2):
    return fs(pr(ds, a, b, col)["d"], p)


def ci(ds, a, b, col="corr", p=2):
    r = pr(ds, a, b, col)
    return f"[{r['lo']:+.{p}f}, {r['hi']:+.{p}f}]"


def fp(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def holm_adj(ps):
    ps = np.asarray(ps)
    adj, run = np.empty_like(ps), 0.0
    for i, j in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, ps[j] * (len(ps) - i)))
        adj[j] = run
    return adj


def _main_family():
    return json.load(open(f"{ROOT}/result/final_esli_holm.json"))


def _new_family():
    return json.load(open(f"{ROOT}/result/new_method_esli_holm.json"))


def ph_raw(ds, a, b, col="corr"):
    """Önceden belirlenmiş Holm ailesindeki düzeltilmiş p (ana aile ya da yeni yöntem ailesi)."""
    for r in _main_family()[ds]:
        if r["a"] == a and r["b"] == b and r["m"] == col:
            return r["ph"]
    for r in _new_family()[ds]:
        if r["a"] == a and r["b"] == b:
            return r[col]["ph"]
    raise KeyError(f"Holm ailesinde yok: {ds} {a}-{b} {col}")


def ph(ds, a, b, col="corr"):
    return fp(ph_raw(ds, a, b, col))


def family_size(ds):
    return len(_main_family()[ds])


def band(ds, meth, mod, b, p=1):
    kind = "final" if ds == V else "band"
    rs = runs(ds, meth, kind)[:3]
    return fm(100 * np.mean([r["test_clean"]["fused"] - r["test_band_noise"]["1.0"][mod][str(b - 1)]["fused"] for r in rs]), p)


def alloc_v(ds, meth, mod):
    return np.mean([r["log"][-1]["diag"]["in_" + mod]["sigma"] for r in runs(ds, meth)], axis=0)


def alloc(ds, meth, mod):
    return ", ".join(f"{x:.2f}" for x in alloc_v(ds, meth, mod))


def beta(ds, meth="attn_in_adv_xm"):
    x = np.mean([r["log"][-1]["diag"]["in_beta"]["sigma"] for r in runs(ds, meth)], axis=0)
    return f"({x[0]:.2f}, {x[1]:.2f})"


def spec_vec(ds, key):
    """key: 'img güç', 'aud güç', 'img katsayı', veya 'img pembe 0.3' / 'img bulanık 2' ..."""
    txt = open(f"{ROOT}/result/spektrum_{ds}.md", encoding="utf-8").read()
    mod, what = key.split(" ", 1)
    if what in ("güç", "katsayı"):
        line = re.search(rf"- {mod} \([^\n]*", txt).group(0)
        return [float(x) for x in re.search(what + r" payı \[([^\]]*)\]", line).group(1).split(",")]
    sec = txt.split("test bozulmalarının")[1]
    return [float(x) for x in re.search(rf"- {mod} {re.escape(what)}: \[([^\]]*)\]", sec).group(1).split(",")]


def low_power_span():
    x = [100 * spec_vec(d_, f"{mo} güç")[0] for d_ in ALL for mo in ("img", "aud")]
    return f"{min(x):.1f}--{max(x):.1f}"


def high_power(ds, mod, p=2):
    s = spec_vec(ds, f"{mod} güç")
    return fm(100 * (s[2] + s[3]), p)


def high_power_max():
    return fm(max(100 * sum(spec_vec(d_, f"{mo} güç")[2:]) for d_ in ALL for mo in ("img", "aud")), 1)


def coef_low_span():
    x = [100 * spec_vec(d_, f"{mo} katsayı")[0] for d_ in ALL for mo in ("img", "aud")]
    return f"{min(x):.0f}--{max(x):.0f}"


def _corr_keys(ds):
    txt = open(f"{ROOT}/result/spektrum_{ds}.md", encoding="utf-8").read().split("test bozulmalarının")[1]
    return re.findall(r"- (img|aud) ((?:pembe|bulanık) [\d.]+):", txt)


def corr_low_span():
    x = [100 * spec_vec(d_, f"{mo} {k}")[0] for d_ in ALL for mo, k in _corr_keys(d_)]
    return f"{min(x):.0f}--{max(x):.0f}"


def corr_high_max():
    return fm(max(100 * spec_vec(d_, f"{mo} {k}")[3] for d_ in ALL for mo, k in _corr_keys(d_)), 1)


# ---- girdi düzeyinde modalite kaldırma
IND = ["attn_none", "attn_in_rand", "attn_in_adv_xm", "attn_in_rsn"]


def ind_rows():
    out = []
    for ds in ALL:
        for k in IND:
            if has(ds, k, "indrop") and has(ds, k):
                for col in ("clean", "aud_rm", "img_rm", "unseen", "corr"):
                    out.append(dict(ds=ds, m=k, col=col, **paired(arr(ds, k, col, "indrop"), arr(ds, k, col))))
    fam = [r for r in out if r["col"] in ("aud_rm", "img_rm", "corr")]
    for r, q in zip(fam, holm_adj([r["p"] for r in fam])):
        r["ph"] = float(q)
    return out


def ind(ds, k, col):
    return next(r for r in ind_rows() if r["ds"] == ds and r["m"] == k and r["col"] == col)


def ind_d(ds, k, col, p=2):
    return fs(ind(ds, k, col)["d"], p)


def ind_family_size():
    return sum(1 for r in ind_rows() if "ph" in r)


def ind_pair(ds, a, b, col="corr"):
    return paired(arr(ds, a, col, "indrop"), arr(ds, b, col, "indrop"))


# ---- yeni yöntem birleşik tahmin (keşifsel)
def meta(a, b, col):
    ms_, ws = [], []
    for ds in ALL:
        x = arr(ds, a, col) - arr(ds, b, col)
        ms_.append(x.mean())
        ws.append(1.0 / (x.var(ddof=1) / len(x)))
    ms_, ws = np.array(ms_), np.array(ws)
    est, se = (ms_ * ws).sum() / ws.sum(), 1 / np.sqrt(ws.sum())
    return f"{est:+.2f} (CI $[{est - 1.96 * se:+.2f}, {est + 1.96 * se:+.2f}]$)"


# ---- π-noise (VPN) deneyi
VDS = (A, E, C)
VPNM = ["attn_none", "vpn", "vpnmatch", "rand2", "vpneq"]
VNAME = {"attn_none": "no noise", "vpn": "vpn", "vpnmatch": "vpn_match", "rand2": "rand", "vpneq": "vpn_eq"}


def vruns(ds, k):
    if k == "attn_none":
        return runs(ds, k)
    key = ("vpn", ds, k)
    if key not in _cache:
        _cache[key] = [json.load(open(f"{ROOT}/result/vpn_{ds}/{k}_s{s}.json")) for s in range(5)]
    return _cache[key]


def varr(ds, k, col="corr", on=False):
    return np.array([COL[col](r["on"] if (on and "on" in r) else r) for r in vruns(ds, k)]) * 100


def vm(ds, k, col="corr", on=False, p=2):
    return fm(varr(ds, k, col, on).mean(), p)


def vsd(ds, k, col="corr", on=False, p=2):
    return fm(varr(ds, k, col, on).std(ddof=1), p)


VTESTS = [(a, b, col, False) for a, b in (("vpn", "attn_none"), ("vpn", "vpnmatch"), ("vpneq", "rand2"), ("rand2", "attn_none"))
          for col in ("clean", "corr")] + [(a, b, "clean", True) for a, b in (("vpn", "attn_none"), ("vpn", "vpnmatch"), ("vpneq", "rand2"))]


def vfam(ds):
    rows = [dict(a=a, b=b, col=col, on=on, **paired(varr(ds, a, col, on), varr(ds, b, col, on))) for a, b, col, on in VTESTS]
    for r, q in zip(rows, holm_adj([r["p"] for r in rows])):
        r["ph"] = float(q)
    return rows


def vr(ds, a, b, col="corr", on=False):
    return next(r for r in vfam(ds) if (r["a"], r["b"], r["col"], r["on"]) == (a, b, col, on))


def vd(ds, a, b, col="corr", on=False, p=2):
    return fs(vr(ds, a, b, col, on)["d"], p)


def vci(ds, a, b, col="corr", on=False, p=2):
    r = vr(ds, a, b, col, on)
    return f"[{r['lo']:+.{p}f}, {r['hi']:+.{p}f}]"


def vph(ds, a, b, col="corr", on=False):
    return fp(vr(ds, a, b, col, on)["ph"])


def vratio(ds, k, mod):
    """en iyi epoch'ta eğitim gürültüsü rms / girdi rms, tohum ortalaması."""
    return float(np.mean([r["log"][r["best_epoch"]]["noise_rms"][mod] / r["log"][r["best_epoch"]]["x_rms"][mod] for r in vruns(ds, k)]))


def vratio_max_pct():
    return fm(100 * max(vratio(ds, "vpn", mo) for ds in VDS for mo in ("img", "aud")), 1)


def vratio_min_pct():
    return fm(100 * min(vratio(ds, "vpn", mo) for ds in VDS for mo in ("img", "aud")), 2)


def vleak(ds, k, key):
    return fm(100 * np.mean([r["noise_only"][key] for r in vruns(ds, k)]), 1)


GRID = ["1e-6", "1e-5", "1e-4", "1e-3"]


def vgrid(ds, k, lr):
    return json.load(open(f"{ROOT}/result/vpn_tune_{ds}/{k}_lr{lr}.json"))


def vpick(ds, k):
    return "%g" % vruns(ds, k)[0]["args"]["gen_lr"]


# ---- yardımcı: doğrulama/test farkı
def valid_mean(ds, k):
    return fm(100 * np.mean([r["best_valid_fused"] for r in runs(ds, k)]), 0)


# ---- aralıklar -----------------------------------------------------------------------
def dspan(a, b, col="corr", dss=ALL, p=2):
    x = [pr(ds, a, b, col)["d"] for ds in dss if has(ds, a) and has(ds, b)]
    return f"${min(x):+.{p}f}$ to ${max(x):+.{p}f}$"


def praw_min(a, b, col="corr", dss=ALL):
    return fm(min(pr(ds, a, b, col)["p"] for ds in dss), 3)


def ph_min(a, b, col="corr", dss=ALL):
    return fm(min(ph_raw(ds, a, b, col) for ds in dss), 3)


def vph_min(pairs):
    return fm(min(r["ph"] for ds in VDS for r in vfam(ds) if (r["a"], r["b"]) in pairs), 3)


def noinput_max(ds):
    """girdiye dokunmayan yöntemlerin, aynı füzyonun gürültüsüz haline göre bozulma ort. farkının en büyüğü."""
    x = [abs(v(ds, k) - v(ds, "none")) for k in LATE[1:] if has(ds, k)]
    x += [abs(v(ds, k) - v(ds, "attn_none")) for k in ATTN[1:] if has(ds, k)]
    return fm(max(x), 1)


def n_methods():
    return sum(1 for k in METHODS if has(A, k))


def ind_span(col, models=IND, p=2):
    x = [r["d"] for r in ind_rows() if r["col"] == col and r["m"] in models]
    return f"${min(x):+.{p}f}$ to ${max(x):+.{p}f}$"


def ind_collapse_span():
    """her veri setinde en çok çöken kaldırma koşulundaki artışın aralığı (tüm modeller)."""
    col = {A: "img_rm", C: "aud_rm", E: "aud_rm", V: "aud_rm"}
    x = [r["d"] for r in ind_rows() if r["col"] == col[r["ds"]]]
    return f"{min(x):.0f}--{max(x):.0f}"


# ---- küçük tablolar -------------------------------------------------------------------
def tt(name):
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def write(name, lines):
    with open(os.path.join(TEX, name), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def tab_c_main():
    L = [r"\begin{tabular}{@{}l" + "cc" * 4 + r"@{}}", r"\toprule",
         "& " + " & ".join(r"\multicolumn{2}{c}{" + TITLE[x] + "}" for x in ALL) + r" \\",
         "Method" + " & clean & corr." * 4 + r" \\", r"\midrule"]
    best = {(ds, col): max(v(ds, k, col) for k in METHODS if has(ds, k)) for ds in ALL for col in ("clean", "corr")}
    for gname, names in (("Late fusion", LATE), ("Attention fusion", ATTN), ("Attention fusion with input noise", INPUT)):
        L.append(r"\multicolumn{9}{@{}l}{\emph{" + gname + r"}} \\")
        for k in names:
            cells = []
            for ds in ALL:
                for col in ("clean", "corr"):
                    if not has(ds, k):
                        cells.append("--")
                        continue
                    s = m(ds, k, col)
                    cells.append(r"\textbf{" + s + "}" if abs(v(ds, k, col) - best[(ds, col)]) < 1e-12 else s)
            L.append(tt(NAMES[k]) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_c_main.tex", L)


KEY_PAIRS = [("attn_in_rand", "none"), ("attn_in_rand", "attn_none"), ("attn_in_rand", "attn_in_pin_eq"),
             ("attn_in_adv_eq", "attn_in_pin_eq"), ("attn_in_adv_xm", "attn_in_rand"), ("attn_in_adv_xm", "attn_in_fix_xm"),
             ("attn_in_rsn", "attn_in_rand"), ("attn_in_rsn", "attn_in_adv_xm")]


def tab_c_pairs():
    L = [r"\begin{tabular}{@{}l" + "c" * 4 + r"@{}}", r"\toprule",
         "A $-$ B & " + " & ".join(TITLE[x] for x in ALL) + r" \\", r"\midrule"]
    for a, b in KEY_PAIRS:
        top, bot = [], []
        for ds in ALL:
            if has(ds, a) and has(ds, b):
                top.append(f"${d(ds, a, b)}$ ({ph(ds, a, b)})")
                bot.append(r"{\scriptsize $" + ci(ds, a, b) + "$}")
            else:
                top.append("--")
                bot.append("")
        L.append(f"{tt(NAMES[a])} $-$ {tt(NAMES[b])} & " + " & ".join(top) + r" \\")
        L.append(" & " + " & ".join(bot) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_c_pairs.tex", L)


def tab_vpn():
    L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         "& " + " & ".join(r"\multicolumn{2}{c}{" + TITLE[x] + "}" for x in VDS) + r" \\",
         "Method" + " & clean & corr." * 3 + r" \\", r"\midrule",
         r"\multicolumn{7}{@{}l}{\emph{Test noise off}} \\"]
    for on, names in ((False, VPNM), (True, VPNM[1:])):
        if on:
            L += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Test noise on}} \\"]
        for k in names:
            cells = [f"{vm(ds, k, col, on)}$\\pm${vsd(ds, k, col, on)}" for ds in VDS for col in ("clean", "corr")]
            L.append(tt(VNAME[k]) + " & " + " & ".join(cells) + r" \\")
    L += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Training noise rms / input rms (\%), image and audio}} \\"]
    for k in VPNM[1:]:
        cells = [r"\multicolumn{2}{c}{" + f"{100 * vratio(ds, k, 'img'):.2f}, {100 * vratio(ds, k, 'aud'):.2f}" + "}" for ds in VDS]
        L.append(tt(VNAME[k]) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_vpn.tex", L)


def tab_vpn_pairs():
    L = [r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
         "A $-$ B & Outcome & " + " & ".join(TITLE[x] for x in VDS) + r" \\", r"\midrule"]
    for a, b, col, on in VTESTS:
        lab = ("clean" if col == "clean" else "corr. mean") + (", noise on" if on else "")
        cells = [f"${vd(ds, a, b, col, on)}$ {{\\scriptsize ${vci(ds, a, b, col, on)}$}} ({vph(ds, a, b, col, on)})" for ds in VDS]
        L.append(f"{tt(VNAME[a])} $-$ {tt(VNAME[b])} & {lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_vpn_pairs.tex", L)


def tab_vpn_grid():
    L = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
         "Dataset & Method & " + " & ".join(g for g in GRID) + r" \\", r"\midrule"]
    for ds in VDS:
        for k in ("vpn", "vpneq"):
            cells = []
            for g in GRID:
                r = vgrid(ds, k, g)
                e = r["log"][r["best_epoch"]]
                q = [100 * e["noise_rms"][a] / e["x_rms"][a] for a in ("img", "aud")]
                s = f"{100 * r['best_valid_fused']:.2f}"
                if "%g" % float(g) == vpick(ds, k):
                    s = r"\textbf{" + s + "}"
                g3 = lambda x: f"{x:.0f}" if x >= 100 else f"{x:.2g}"
                cells.append(s + (f" ({g3(q[0])}, {g3(q[1])})" if k == "vpn" else ""))
            L.append(f"{TITLE[ds]} & {tt(VNAME[k])} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_vpn_grid.tex", L)


# ---- Resmî-ayar VPN (yazarların kendi eğitim düzeneği; result/vpn_resmi_ozet.json) -------
VRCFG = [("fashion", "dnn3", "A"), ("fashion", "resnet18", "A"), ("cifar10", "dnn3", "A"), ("cifar10", "resnet18", "A"),
         ("fashion", "dnn3", "B"), ("fashion", "resnet18", "B"), ("cifar10", "dnn3", "B"), ("cifar10", "resnet18", "B")]
VRNAME = {"fashion": "Fashion-MNIST", "cifar10": "CIFAR-10", "dnn3": "DNN3", "resnet18": "ResNet18"}
_VO = None


def _vo():
    global _VO
    if _VO is None:
        _VO = json.load(open(os.path.join(ROOT, "result", "vpn_resmi_ozet.json"), encoding="utf-8"))
    return _VO


def vrm(cfg, k, key="test_off"):
    return _vo()["_".join(cfg)]["methods"][k][key]["mean"]


def vrn(cfg):
    return _vo()["_".join(cfg)]["methods"]["vpn"]["noise_ratio_last"]["mean"]


def vrt(cfg, a, b, metric="test_off"):
    for t in _vo()["_".join(cfg)]["tests"]:
        if t["a"] == a and t["b"] == b and t["metric"] == metric:
            return t
    raise KeyError((cfg, a, b, metric))


def vr_noise_span():
    v = [vrn(c) for c in VRCFG]
    return f"{min(v):.2f}--{max(v):.2f}"


def vr_n_active():
    return sum(vrn(c) >= 1.0 for c in VRCFG)


def vr_vpn_best(a="base"):
    """en büyük vpn - a farkı (puan) ve en küçük Holm p, 8 düzenek arasında"""
    ts = [vrt(c, "vpn", a) for c in VRCFG]
    return max(t["d"] for t in ts), min(t["holm"] for t in ts)


def vr_vpn_gain_str(a):
    d, p = vr_vpn_best(a)
    return f"{d:+.2f}"


def vr_vpn_minp(a):
    return f"{vr_vpn_best(a)[1]:.2f}"


def vr_rp_counts():
    """randpix - base: (Holm < .05 ve pozitif, Holm < .05 ve negatif) düzenek sayısı"""
    ts = [vrt(c, "randpix", "base") for c in VRCFG]
    return sum(t["holm"] < .05 and t["d"] > 0 for t in ts), sum(t["holm"] < .05 and t["d"] < 0 for t in ts)


def vr_rp_ratio_span():
    v = [_vo()["_".join(c)]["methods"]["randpix"]["noise_ratio_last"]["mean"] for c in VRCFG]
    return f"{min(v):.0f}--{max(v):.0f}"


def vr_cfg(cfg, a, b):
    t = vrt(cfg, a, b)
    return f"{t['d']:+.2f}"


def tab_vpn_resmi():
    L = [r"\begin{tabular}{@{}llccccccrrr@{}}", r"\toprule",
         r"Data & Net / setting & no noise & \texttt{randpix} & \texttt{vpn} & \texttt{match} & noise/input (\%) & & & & \\",
         r"& & & & & & of \texttt{vpn} & \texttt{vpn}$-$no noise & \texttt{vpn}$-$\texttt{match} & \texttt{randpix}$-$no noise & \\", r"\midrule"]
    L = [r"\begin{tabular}{@{}llcccccccc@{}}", r"\toprule",
         r"Data & Net, setting & no noise & \texttt{randpix} & \texttt{vpn} & \texttt{match} & \texttt{vpn} noise (\%) & \texttt{vpn}$-$no noise & \texttt{vpn}$-$\texttt{match} & \texttt{randpix}$-$no noise \\", r"\midrule"]
    for c in VRCFG:
        def cell(a, b):
            t = vrt(c, a, b)
            return f"${t['d']:+.2f}$ ({t['holm']:.3f})"
        L.append(f"{VRNAME[c[0]]} & {VRNAME[c[1]]}, {c[2]} & {vrm(c, 'base'):.2f} & {vrm(c, 'randpix'):.2f} & {vrm(c, 'vpn'):.2f} & {vrm(c, 'match'):.2f} & {vrn(c):.2f} & "
                 f"{cell('vpn', 'base')} & {cell('vpn', 'match')} & {cell('randpix', 'base')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_vpn_resmi.tex", L)


# ---- Kesin enerjili yeniden test (SAEEN ve kontroller; result/confirm_v2_ozet.json) ----------
EXDS = ("avmnist", "ave", "cremad")
EXTITLE = {"avmnist": "AV-MNIST", "ave": "AVE", "cremad": "CREMA-D"}
EXM = ["ex_rand", "ex_rsn", "ex_spec", "ex_low", "saeen_static", "saeen_dynamic", "saeen_shuffle"]
EXNAME = {"ex_rand": "ex_rand", "ex_rsn": "ex_rsn", "ex_spec": "ex_spec", "ex_low": "ex_low", "saeen_static": "saeen_static",
          "saeen_dynamic": "saeen_dynamic", "saeen_shuffle": "saeen_shuffle"}
_CO = None


def _co():
    global _CO
    if _CO is None:
        _CO = json.load(open(os.path.join(ROOT, "result", "confirm_v2_ozet.json"), encoding="utf-8"))
    return _CO


def exm(ds, m, col="corr"):
    return f"{_co()[ds]['_means'][m][col]:.2f}"


def exsd(ds, m, col="corr"):
    return f"{_co()[ds]['_means'][m][col + '_sd']:.2f}"


def _ext(ds, a, b):
    d = _co()[ds]
    k = f"{a}-{b}"
    if k in d:
        return d[k]["corr"], d[k].get("holm"), d[k].get("clean")
    return d["_secondary"][k], None, None


def exd(ds, a, b):
    return f"{_ext(ds, a, b)[0]['mean']:+.2f}"


def exci(ds, a, b):
    c = _ext(ds, a, b)[0]
    return f"[{c['lo']:+.2f}, {c['hi']:+.2f}]"


def exh(ds, a, b):
    h = _ext(ds, a, b)[1]
    return f"{h:.3f}" if h is not None else "--"


def exp_(ds, a, b):
    return f"{_ext(ds, a, b)[0]['p']:.3f}"


def extost(ds, a, b):
    return f"{_ext(ds, a, b)[0]['tost1']:.3f}"


def excl(ds, a, b):
    c = _ext(ds, a, b)[2]
    return f"{c['mean']:+.2f}" if c else "--"


def ex_n_pass():
    """kural: Holm sonrası ex_rand ve ex_rsn'i geçen (pozitif, Holm<.05, temiz kayıp>=-1) veri seti sayısı, static ve dynamic için"""
    out = {}
    for a in ("saeen_static", "saeen_dynamic"):
        n = 0
        for ds in EXDS:
            ok = True
            for b in ("ex_rand", "ex_rsn"):
                c, h, cl = _ext(ds, a, b)
                ok = ok and c["mean"] > 0 and h is not None and h < 0.05 and cl["mean"] >= -1.0
            n += ok
        out[a] = n
    return out


def ex_pass_str():
    p = ex_n_pass()
    return f"{p['saeen_static']} and {p['saeen_dynamic']}"


def ex_min_holm_vs(b):
    return f"{min(_co()[ds][f'{a}-{b}']['holm'] for ds in EXDS for a in ('saeen_static', 'saeen_dynamic')):.2f}"


def ex_span_vs(b):
    v = [_ext(ds, a, b)[0]["mean"] for ds in EXDS for a in ("saeen_static", "saeen_dynamic")]
    return f"{min(v):+.2f} to {max(v):+.2f}"


def tab_exact():
    L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         "& " + " & ".join(r"\multicolumn{2}{c}{" + EXTITLE[x] + "}" for x in EXDS) + r" \\",
         "Method" + " & clean & corr." * 3 + r" \\", r"\midrule"]
    for m in EXM:
        cells = [f"{exm(ds, m, col)}$\\pm${exsd(ds, m, col)}" for ds in EXDS for col in ("clean", "corr")]
        L.append(tt(EXNAME[m]) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_exact.tex", L)


def tab_exact_tests():
    fam = [(a, b) for a in ("saeen_static", "saeen_dynamic") for b in ("ex_rand", "ex_rsn", "ex_spec")]
    L = [r"\begin{tabular}{@{}llccc@{}}", r"\toprule", "A $-$ B & Outcome & " + " & ".join(EXTITLE[x] for x in EXDS) + r" \\", r"\midrule"]
    for a, b in fam:
        cells = [f"${exd(ds, a, b)}$ {{\\scriptsize ${exci(ds, a, b)}$}} ({exh(ds, a, b)}; {extost(ds, a, b)})" for ds in EXDS]
        L.append(f"{tt(a)} $-$ {tt(b)} & corr. mean & " + " & ".join(cells) + r" \\")
        cells = [f"${excl(ds, a, b)}$" for ds in EXDS]
        L.append(" & clean & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    for a, b in (("ex_rsn", "ex_rand"), ("ex_spec", "ex_rand"), ("ex_low", "ex_rand"), ("saeen_static", "saeen_shuffle"), ("saeen_dynamic", "saeen_shuffle"), ("saeen_dynamic", "saeen_static")):
        try:
            cells = [f"${exd(ds, a, b)}$ {{\\scriptsize ${exci(ds, a, b)}$}} ({exp_(ds, a, b)})" for ds in EXDS]
        except KeyError:
            continue
        L.append(f"{tt(a)} $-$ {tt(b)} & corr. mean (raw $p$) & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_exact_tests.tex", L)


# ---- Bozulma-ailesi kontrastı (result/contrast_ozet.json; keşif) ----------------------------
_CT = None
CTNAME = {"avmnist": "AV-MNIST", "ave": "AVE", "cremad": "CREMA-D"}


def _ct():
    global _CT
    if _CT is None:
        _CT = json.load(open(os.path.join(ROOT, "result", "contrast_ozet.json"), encoding="utf-8"))["rows"]
    return _CT


def ctr(ds, a="ex_rsn", b="ex_rand"):
    return [r for r in _ct() if r["ds"] == ds and r["a"] == a][0]


def ctc(ds, key="c", a="ex_rsn"):
    return f"{ctr(ds, a)[key]:+.2f}"


def cth(ds, a="ex_rsn"):
    h = ctr(ds, a)["holm"]
    return f"{h:.3f}"


def tab_contrast():
    L = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"Data & A $-$ B & pink diff. & Gaussian diff. & contrast $C$ [95\,\% CI] & Holm $p$ & $C$ image / audio \\", r"\midrule"]
    for r in _ct():
        L.append(f"{CTNAME[r['ds']]} & {tt(r['a'])} $-$ {tt(r['b'])} & ${r['pink']:+.2f}$ & ${r['gauss']:+.2f}$ & ${r['c']:+.2f}$ [${r['lo']:+.2f}$, ${r['hi']:+.2f}$] & {r['holm']:.3f} & ${r['c_img']:+.2f}$ / ${r['c_aud']:+.2f}$ \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_contrast.tex", L)


# ---- DC / spektrum ölçümü (result/audit/dc_spectrum.json; kendi örneklemi: eğitimden rastgele 384, modelin gördüğü ön işleme) ----
_DCS = None


def _dcs():
    global _DCS
    if _DCS is None:
        _DCS = json.load(open(os.path.join(ROOT, "result", "audit", "dc_spectrum.json"), encoding="utf-8"))
    return _DCS


def dc_low_span(dc_removed=False):
    k = "low_band_share_dc_removed_mean" if dc_removed else "low_band_share_with_dc_mean"
    v = [100 * r[k] for r in _dcs()]
    return f"{min(v):.1f}--{max(v):.1f}"


def dc_share_span(spec_only=True):
    v = [100 * r["dc_share_total_energy"][0] for r in _dcs() if (("spektrogram" in r["tag"]) or ("ses" in r["tag"])) == spec_only]
    return f"{min(v):.0f}--{max(v):.0f}"


def tab_dc():
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"Input (training subset, model preprocessing) & DC / total energy & lowest band, with DC & lowest band, DC removed \\", r"\midrule"]
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"Input & DC share of energy & lowest band (with DC) & lowest band (DC removed) \\", r"\midrule"]
    for r in _dcs():
        tag = r["tag"].replace("görüntü", "image").replace("ses (spektrogram)", "audio (spectrogram)").replace("ses (log-spektrogram)", "audio (log-spectrogram)").replace("(orta kare, normalize)", "(centre frame, normalised)")
        L.append(f"{tag} & {100 * r['dc_share_total_energy'][0]:.1f} & {100 * r['low_band_share_with_dc_mean']:.1f} & {100 * r['low_band_share_dc_removed_mean']:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_dc.tex", L)


# ---- ayar denetimi --------------------------------------------------------------------
def check_settings():
    want = {A: dict(epochs=30, bs=128, lr=0.001, opt="adam"),
            C: dict(epochs=50, bs=64, lr=0.001, opt="sgd", wd=0.0001, lr_step=35, pretrained="img", ogm_alpha=0.8),
            E: dict(epochs=50, bs=64, lr=0.001, opt="sgd", wd=0.0001, lr_step=35, pretrained="img", ogm_alpha=0.8),
            V: dict(epochs=12, bs=64, lr=0.001, opt="sgd", wd=0.0001, lr_step=8, pretrained="img", ogm_alpha=0.8)}
    common = dict(k=4, sigma_max=1.0, adv_mix=0.5, sigma0=0.3, lam_kl=0.01, p_drop=0.25, q_base=0.2, rho_src="conf",
                  layers=2, heads=4, d_model=128)
    bad, n = [], 0
    want[A]["ogm_alpha"] = 0.5
    for ds in ALL:
        for k in METHODS:
            if not has(ds, k):
                continue
            for r in runs(ds, k):
                for key, val in {**common, **want[ds]}.items():
                    if key in r["args"]:
                        n += 1
                        if r["args"][key] != val:
                            bad.append(f"{ds} {k} s{r['seed']}: {key}={r['args'][key]} (metin: {val})")
    return n, sorted(set(bad))


# ---- şablon ---------------------------------------------------------------------------
def norm(s):
    return re.sub(r"[\s$+]", "", s.replace("\\,", "").replace("−", "-"))


def render(name, env, report):
    src = open(os.path.join(TEX, name + "_template.tex"), encoding="utf-8").read()

    def sub(mm):
        body = mm.group(1)
        expr, old = body.rsplit("|", 1) if "|" in body else (body, None)
        try:
            val = str(eval(expr, env))
        except Exception as ex:
            raise SystemExit(f"{name}: «{body}» hesaplanamadı: {type(ex).__name__}: {ex}")
        report["n"] += 1
        if old is not None:
            report["checked"] += 1
            if norm(val) != norm(old):
                report["bad"].append(f"| {name} | `{expr}` | {old} | {val} |")
        return val

    out = re.sub(r"«(.*?)»", sub, src)
    head = f"% BU DOSYA ÜRETİLDİ: kod/sipn/build_paper.py ({name}_template.tex). Elle düzenlemeyin.\n"
    with open(os.path.join(TEX, name + ".tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write(head + out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for f in (tab_c_main, tab_c_pairs, tab_vpn, tab_vpn_pairs, tab_vpn_grid, tab_vpn_resmi, tab_exact, tab_exact_tests, tab_contrast, tab_dc):
        f()
    env = dict(globals())
    env.update(rand="attn_in_rand", an="attn_none", mn="attn_in_pin_eq", mx="attn_in_adv_eq", xm="attn_in_adv_xm",
               fxm="attn_in_fix_xm", low="attn_in_fix_low", spc="attn_in_spec", kl="attn_in_pin", rsn="attn_in_rsn",
               rwn="attn_in_rwn", fix="attn_in_gauss")
    report = dict(n=0, checked=0, bad=[])
    for name in ("main", "supplement"):
        if os.path.exists(os.path.join(TEX, name + "_template.tex")):
            render(name, env, report)
    ns, bad_s = check_settings()
    out = ["# Sayı denetimi (build_paper.py çıktısı)", "",
           f"- Şablonlardan hesaplanan değer sayısı: {report['n']}",
           f"- Bunların önceki elle yazılmış metindeki değerle karşılaştırılanı: {report['checked']}; uyuşmayan: {len(report['bad'])}",
           f"- Koşu ayarları denetimi: {ns} alan karşılaştırıldı, uyuşmayan: {len(bad_s)}", ""]
    if report["bad"]:
        out += ["| dosya | ifade | eski metin | sonuç dosyasından |", "|---|---|---|---|"] + report["bad"]
    out += [""] + bad_s
    open(os.path.join(ROOT, "result", "sayi_denetimi.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out[:60]))


if __name__ == "__main__":
    main()
