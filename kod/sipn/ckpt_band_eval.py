"""Kaydedilmiş checkpoint'lerle test-zamanı bant müdahalesi (görev 4.2): her modalite m, radyal bant k ve şiddet s için
yalnız o banda kesin-enerjili gürültü (hedef rms = s * rms(x)) eklenir; doğruluk ve CE artışı ölçülür. TEST kümesi kullanılır,
fakat yalnızca TANI amaçlı (hiçbir seçimde kullanılmaz). Çalıştırma (GPU gerekir):
  python -I kod/sipn/ckpt_band_eval.py run <avmnist|ave|cremad> <yöntem> <seed>     -> result/v2_<ds>/bandeval/<yöntem>_s<seed>.json
  python -I kod/sipn/ckpt_band_eval.py agg <avmnist|ave|cremad>                      -> result/bandeval_<ds>.md
Sonuçlar tohumlar arası ortalama ± std (n belirtilir). En kötü bant (worst-band) = modalite başına en düşük doğruluk."""
import sys, os, json, glob, argparse
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "audit"))
import numpy as np
import torch
import torch.nn.functional as F
import train as T
from data import load_avmnist, load_cremad, cremad_inputs, batches
from exact_energy import exact_noise

K = 4
STR = (0.25, 0.5, 1.0)
CFG = {"avmnist": ("dataset/avmnist_indirme/avmnist", {"pretrained": "none"}),
       "cremad": ("dataset/cremad_islenmis", {"pretrained": "img"}), "ave": ("dataset/ave_islenmis", {"pretrained": "img"})}


@torch.no_grad()
def run(ds, method, seed):
    dev = "cuda"
    out = f"result/v2_{ds}/bandeval/{method}_s{seed}.json"
    if os.path.exists(out):
        return
    ck = f"result/v2_{ds}/ckpt/{method}_s{seed}.pt"
    if not os.path.exists(ck):
        print("checkpoint yok:", ck); return
    data_dir, kw = CFG[ds]
    os.environ.setdefault("TORCH_HOME", os.path.abspath("dataset/pretrained"))
    if ds == "avmnist":
        data = load_avmnist(data_dir, dev)
    else:
        data = load_cremad(data_dir, dev); T.PREP = cremad_inputs
    prep = T.PREP
    bargs = argparse.Namespace(dataset=ds, method="attn_none", d_model=128, layers=2, heads=4, pretrained=kw["pretrained"], k=4)
    net = T.build(bargs).to(dev)
    net.load_state_dict(torch.load(ck, map_location=dev)); net.eval()
    g = torch.Generator(device=dev).manual_seed(777)
    MODS = T.MODS
    acc = {(m, k, s): [0, 0.0] for m in MODS for k in range(K) for s in STR}
    clean = [0, 0.0]; n = 0
    def logits(i, a):
        return net.fusion(net.maps(i, a))
    for img, aud, y in batches(data["test"], 250, shuffle=False):
        i, a = prep(img, aud, False)
        l0 = logits(i, a); ce0 = F.cross_entropy(l0, y, reduction="none")
        clean[0] += (l0.argmax(1) == y).sum().item(); clean[1] += ce0.sum().item(); n += len(y)
        for m in MODS:
            x = i if m == "img" else a
            for k in range(K):
                pi = torch.zeros(len(y), K, device=dev); pi[:, k] = 1.0
                for s in STR:
                    d = exact_noise(x, pi, torch.full((len(y),), s, device=dev), K, gen=g)
                    l = logits(x + d, a) if m == "img" else logits(i, x + d)
                    acc[(m, k, s)][0] += (l.argmax(1) == y).sum().item()
                    acc[(m, k, s)][1] += (F.cross_entropy(l, y, reduction="none") - ce0).sum().item()
    res = {"method": method, "seed": seed, "dataset": ds, "n_test": n, "clean_acc": clean[0] / n, "ckpt": ck,
           "cells": {f"{m}|{k}|{s}": {"acc": v[0] / n, "dCE": v[1] / n} for (m, k, s), v in acc.items()}}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print("ok", out)


def agg(ds):
    fs = sorted(glob.glob(f"result/v2_{ds}/bandeval/*.json"))
    by = {}
    for f in fs:
        r = json.load(open(f)); by.setdefault(r["method"], []).append(r)
    md = [f"# Test-zamanı bant müdahalesi ({ds}; kaydedilmiş checkpoint'ler; TANI amaçlı)\n",
          "Her hücre: yalnız o banda kesin-enerjili gürültü (hedef rms = s·rms(x)), doğruluk kaybı (puan; temiz − gürültülü) ve CE artışı (nat), tohum ortalaması ± std. Bant 0 = en düşük radyal bant. En kötü bant = modalite başına en büyük doğruluk kaybı.\n"]
    for s in STR:
        md += [f"\n## şiddet s = {s}\n", "| yöntem (n) | temiz | img b0 | img b1 | img b2 | img b3 | aud b0 | aud b1 | aud b2 | aud b3 | en kötü img | en kötü aud |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, rs in sorted(by.items()):
            def cell(mod, k):
                v = np.array([(r["clean_acc"] - r["cells"][f"{mod}|{k}|{s}"]["acc"]) * 100 for r in rs])
                return v
            row = [f"{m} ({len(rs)})", f"{np.mean([r['clean_acc'] for r in rs]) * 100:.2f}"]
            worst = {}
            for mod in ("img", "aud"):
                for k in range(K):
                    v = cell(mod, k); row.append(f"{v.mean():.2f}±{(v.std(ddof=1) if len(v) > 1 else float('nan')):.2f}")
                worst[mod] = np.max([cell(mod, k).mean() for k in range(K)])
            row += [f"{worst['img']:.2f}", f"{worst['aud']:.2f}"]
            md.append("| " + " | ".join(row) + " |")
    open(f"result/bandeval_{ds}.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        agg(sys.argv[2])
