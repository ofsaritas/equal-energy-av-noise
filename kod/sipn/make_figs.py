"""result/ altındaki JSON ve spektrum dosyalarından tex/fig_*.pdf üretir (sayılar elle yazılmaz).
Kullanım: make_figs.py   (proje kökünden)"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_paper import NAMES  # makaledeki adlar

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tex")
DS = {"avmnist": "AV-MNIST", "cremad": "CREMA-D", "ave": "AVE", "vgg": "VGG-30"}
PANELS = [(d, m) for d in DS for m in ("img", "aud")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})
C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#000000"]
GAUSS = [("test_aud_noise", "0.3"), ("test_aud_noise", "0.5"), ("test_img_noise", "0.3"), ("test_img_noise", "0.5")]
UNSEEN = [("test_img_blur", "1.0"), ("test_img_blur", "2.0"), ("test_img_pink", "0.3"), ("test_img_pink", "0.5"),
          ("test_aud_pink", "0.3"), ("test_aud_pink", "0.5")]
DROP = [("test_drop_aud", None), ("test_drop_img", None)]
val = lambda r, k, l: (r[k][l] if l else r[k])["fused"]
corr = lambda r: np.mean([val(r, k, l) for k, l in GAUSS + DROP + UNSEEN])
def load(d, m, n=None):
    n = n or (3 if d.endswith("vgg") else 5)
    fs = [f"{ROOT}/result/{d}/{m}_s{s}.json" for s in range(n)]
    return [json.load(open(f)) for f in fs] if all(os.path.exists(f) for f in fs) else []


def band_list(txt, key):
    m = re.search(key + r" \[([^\]]+)\]", txt)
    return [float(x) for x in m.group(1).split(",")]


# ---- Şekil 1: sinyal gücünün ve bozulma enerjisinin banda dağılımı
fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.6), sharey=True)
for a, ds in zip(ax, DS):
    txt = open(f"{ROOT}/result/spektrum_{ds}.md", encoding="utf-8").read()
    lines = txt.split("\n")
    rows = {}
    for ln in lines:
        m = re.match(r"- (img|aud) \(", ln)
        if m:
            rows[m.group(1) + " sinyal"] = band_list(ln, "güç payı")
            rows["katsayı"] = band_list(ln, "katsayı payı")
        m = re.match(r"- (img|aud) (pembe|bulanık) (\d+(?:\.\d+)?):\s*\[([^\]]+)\]", ln)
        if m:
            rows[f"{m.group(1)} {m.group(2)} {m.group(3)}"] = [float(x) for x in m.group(4).split(",")]
    sel = [("katsayı", "Share of coefficients", "#BBBBBB"), ("img sinyal", "Image power", C[0]), ("aud sinyal", "Audio power", C[1]),
           ("img bulanık 2", "Image blur σ=2 (energy)", C[2]), ("img pembe 0.3", "Image pink (energy)", C[3]), ("aud pembe 0.3", "Audio pink (energy)", C[4])]
    w = 0.8 / len(sel)
    for i, (k, lab, c) in enumerate(sel):
        a.bar(np.arange(4) + i * w - 0.4 + w / 2, rows[k], w, label=lab, color=c)
    a.set_xticks(range(4)); a.set_xticklabels(["1 (low)", "2", "3", "4 (high)"]); a.set_xlabel("Radial frequency band"); a.set_title(DS[ds])
ax[0].set_ylabel("Share of total"); ax[3].legend(fontsize=5, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_spectrum.pdf"); plt.close(fig)

# ---- Şekil 2: öğrenilen/sabit dağılımlar (son epoch, göreli genlik; beyaz = 1) ve sağlamlık
fig, ax = plt.subplots(2, 4, figsize=(7.4, 4.2)); ax = ax.T.flatten()
meths = [("attn_in_pin_eq", "in_min", C[0]), ("attn_in_adv_eq", "in_max", C[1]), ("attn_in_spec", "in_spec", C[2]), ("attn_in_fix_low", "in_fix_low", C[3])]
for j, (ds, mod) in enumerate(PANELS):
    for i, (m, lab, c) in enumerate(meths):
        rs = load(f"final_{ds}", m)
        if not rs:
            continue
        v = np.mean([r["log"][-1]["diag"]["in_" + mod]["sigma"] for r in rs], axis=0)
        ax[j].bar(np.arange(4) + i * 0.2 - 0.3, v, 0.2, color=c, label=lab)
    ax[j].axhline(1, color="k", lw=0.6, ls="--")
    ax[j].set_xticks(range(4)); ax[j].set_xticklabels(["1", "2", "3", "4"]); ax[j].set_xlabel("Band")
    ax[j].set_title(f"{DS[ds]}, {'image' if mod == 'img' else 'audio'}", fontsize=8)
ax[0].set_ylabel("Relative noise amplitude")
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{OUT}/fig_alloc.pdf"); plt.close(fig)

# ---- Şekil 3: tek bant duyarlılığı
fig, ax = plt.subplots(2, 4, figsize=(7.4, 4.2), sharey=False); ax = ax.T.flatten()
names = [("none", "none (late)", "#888888"), ("attn_none", "attn_none", C[4]), ("attn_in_rand", "in_rand", C[0]),
         ("attn_in_pin_eq", "in_min", C[1]), ("attn_in_adv_xm", "in_max_xm", C[2]), ("attn_in_rsn", "in_rsn", C[3])]
for j, (ds, mod) in enumerate(PANELS):
    for m, lab, c in names:
        rs = load(f"band_{ds}" if ds != "vgg" else "final_vgg", m, 3)
        if not rs:
            continue
        v = [np.mean([r["test_clean"]["fused"] - r["test_band_noise"]["1.0"][mod][str(b)]["fused"] for r in rs]) * 100 for b in range(4)]
        ax[j].plot(range(1, 5), v, "-o", ms=3, lw=1, color=c, label=lab)
    ax[j].set_xticks(range(1, 5)); ax[j].set_xlabel("Band with noise")
    ax[j].set_title(f"{DS[ds]}, {'image' if mod == 'img' else 'audio'}", fontsize=8)
ax[0].set_ylabel("Accuracy lost (points)")
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=6, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{OUT}/fig_band.pdf"); plt.close(fig)

# ---- Şekil 4: bozulma ortalaması, yöntemler (5 tohum ort ± std, tohumlar nokta)
order = ["none", "gauss", "moddrop", "ogmge", "tempo_fwd", "pini", "sipn", "attn_none", "attn_drop", "attn_gauss", "attn_pin",
         "attn_in_gauss", "attn_in_pin", "attn_in_pin_eq", "attn_in_rand", "attn_in_spec", "attn_in_fix_low", "attn_in_adv_eq",
         "attn_in_fix_xm", "attn_in_adv_xm", "attn_in_rwn", "attn_in_rsn"]
fig, ax = plt.subplots(1, 4, figsize=(7.4, 4.6), sharey=True)
for a, ds in zip(ax, DS):
    for i, m in enumerate(order):
        rs = load(f"final_{ds}", m)
        if not rs:
            continue
        v = np.array([corr(r) for r in rs]) * 100
        col = C[0] if m.startswith("attn_in") else (C[1] if m.startswith("attn") else "#888888")
        a.barh(i, v.mean(), 0.7, xerr=v.std(ddof=1), color=col, error_kw={"lw": 0.7})
        a.plot(v, [i] * len(v), ".", color="k", ms=2)
    a.set_yticks(range(len(order))); a.set_yticklabels([NAMES[k] for k in order], fontsize=7)
    a.invert_yaxis(); a.set_xlabel("Corruption mean (%)"); a.set_title(DS[ds])
fig.tight_layout(); fig.savefig(f"{OUT}/fig_robust.pdf"); plt.close(fig)
print("ok")
