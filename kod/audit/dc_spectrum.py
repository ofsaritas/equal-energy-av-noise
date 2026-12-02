"""DC ve spektrum analizi (görev 4.2): eğitim verisinden alt örnek üzerinde radyal bant enerji payı, DC payı, DC çıkarılınca bant payı,
spektrogramda zaman/frekans ekseni modülasyonu. CPU, salt okunur. Çalıştırma: CUDA_VISIBLE_DEVICES="" python -I kod/audit/dc_spectrum.py
Çıktı: result/audit/dc_spectrum.{json,md}. Girdi = modelin gördüğü ön işlenmiş tensör (AV-MNIST: ham [0,1]; CREMA-D/AVE/VGG: orta kare + ImageNet normalizasyonu, spektrogram olduğu gibi).
Bant tanımı: exact_energy.radial_bands (K=4, 0 = en düşük). Enerji payı Hermitian ağırlıklı Parseval ile (band_energy_share).
Sınırlar: log-dönüşümün etkisi ayrılamaz (depolanan spektrogramlar zaten log-ölçekli: ham güç spektrogramı yok) -> NOT_RUN; N=ALT ÖRNEK sayısı."""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "kod/sipn"); sys.path.insert(0, "kod/audit")
import numpy as np, torch
from exact_energy import band_energy_share, radial_bands, herm_weights
from data import cremad_inputs

N = 384
K = 4
rng = np.random.default_rng(0)


def shares(x):
    """x: (b,c,h,w) -> (b,K) bant enerji payı"""
    return band_energy_share(x, K).double()


def stats_of(x, tag):
    """DC dahil / DC çıkarılmış bant payları, DC'nin toplam enerji payı, eksenel modülasyon."""
    x = x.double()
    tot = x.pow(2).mean(dim=(1, 2, 3))
    dcmean = x.mean(dim=(2, 3), keepdim=True)
    dc_share = (dcmean.pow(2).mean(dim=(1, 2, 3)) / tot.clamp_min(1e-12))
    s_all = shares(x)
    xa = x - dcmean
    s_ac = shares(xa)
    # eksen ayrık: 2D rfft genlik karesi; satır ekseni (h) ve sütun ekseni (w) için düşük frekans payı (DC hariç, ilk 1/4)
    F = torch.fft.rfft2(xa, norm="ortho").abs().pow(2).sum(1)  # (b,h,wf)
    h, wf = F.shape[1], F.shape[2]
    hq = torch.fft.fftfreq(h).abs()
    low_h = (hq <= 0.125)  # satır frekansı <= 1/8 çevrim/örnek
    tot_ac = F.sum(dim=(1, 2)).clamp_min(1e-12)
    share_h_low = F[:, low_h, :].sum(dim=(1, 2)) / tot_ac
    low_w = torch.arange(wf) <= int(0.25 * wf)
    share_w_low = F[:, :, low_w].sum(dim=(1, 2)) / tot_ac
    f = lambda t: [round(float(t.mean()), 4), round(float(t.std()), 4)]
    return {"tag": tag, "n": int(x.shape[0]), "shape": list(x.shape[1:]),
            "dc_share_total_energy": f(dc_share),
            "band_share_with_dc": [f(s_all[:, k]) for k in range(K)],
            "band_share_dc_removed": [f(s_ac[:, k]) for k in range(K)],
            "axis_low_share_row": f(share_h_low), "axis_low_share_col": f(share_w_low),
            "low_band_share_with_dc_mean": round(float(s_all[:, 0].mean()), 4),
            "low_band_share_dc_removed_mean": round(float(s_ac[:, 0].mean()), 4)}


out = []
# AV-MNIST
d = "dataset/avmnist_indirme/avmnist"
from data import load_avmnist
tri, tra, _ = load_avmnist(d, "cpu")["train"]
idx = torch.from_numpy(np.sort(rng.choice(len(tri), N, replace=False)))
ti, ta = tri[idx].float(), tra[idx].float()
out.append(stats_of(ti, "AV-MNIST görüntü"))
out.append(stats_of(ta, "AV-MNIST ses (spektrogram)"))
# CREMA-D, AVE, VGG-30
for name, dd in (("CREMA-D", "dataset/cremad_islenmis"), ("AVE", "dataset/ave_islenmis"), ("VGGSound-30", "dataset/vgg_islenmis")):
    fr = np.load(os.path.join(dd, "frames.npy"), mmap_mode="r")
    sp = np.load(os.path.join(dd, "audio_spec.npy"), mmap_mode="r")
    split = np.load(os.path.join(dd, "split.npy"))
    tr = np.where(split == 0)[0]
    sel = np.sort(rng.choice(tr, N, replace=False))
    f_t = torch.from_numpy(np.ascontiguousarray(fr[sel])); s_t = torch.from_numpy(np.ascontiguousarray(sp[sel]))
    im, au = cremad_inputs(f_t, s_t, False)
    out.append(stats_of(im, f"{name} görüntü (orta kare, normalize)"))
    out.append(stats_of(au, f"{name} ses (log-spektrogram)"))

os.makedirs("result/audit", exist_ok=True)
json.dump(out, open("result/audit/dc_spectrum.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
md = ["# DC ve spektrum analizi (eğitim alt örneği N=384/veri seti, CPU)\n",
      "Bant 0 = en düşük radyal bant (K=4, `exact_energy.radial_bands`). Pay = Hermitian ağırlıklı gerçek uzay enerji payı, ortalama ± std (örnekler arası). DC çıkarma = kanal başına uzaysal ortalamanın çıkarılması.\n",
      "| girdi | şekil | DC / toplam enerji | bant 0 payı (DC dahil) | bant 0 payı (DC çıkarılmış) | bant 1 (AC) | bant 2 (AC) | bant 3 (AC) | düşük frekans payı satır / sütun (DC çıkarılmış) |", "|---|---|---|---|---|---|---|---|---|"]
for r in out:
    b = r["band_share_dc_removed"]
    md.append(f"| {r['tag']} | {r['shape']} | {r['dc_share_total_energy'][0]:.3f} ± {r['dc_share_total_energy'][1]:.3f} | {r['band_share_with_dc'][0][0]:.3f} | {b[0][0]:.3f} ± {b[0][1]:.3f} | {b[1][0]:.3f} | {b[2][0]:.3f} | {b[3][0]:.3f} | {r['axis_low_share_row'][0]:.3f} / {r['axis_low_share_col'][0]:.3f} |")
md += ["\nOkuma: 'bant 0 (DC çıkarılmış)', DC dışı en düşük bandın payıdır. Makaledeki 'düşük bant %94.6–99.5' ifadesi DC dahil bant 0 payıyla uyumlu mudur, DC çıkarılınca sürüyor mu: tabloda iki sütun karşılaştırılır. Eksen payları: satır = spektrogramda frekans ekseni, sütun = zaman ekseni (görüntüde dikey/yatay). Radyal bantlar fiziksel ses frekansı değildir.",
       "NOT_RUN: log-dönüşümün etkisini ayırmak (ham güç spektrogramı depolanmadı); eksen-ayrık maskelerle eğitim; kanal-ortalaması çıkarılmış ayrı bir varyant (tek kanallı girdilerde DC çıkarma ile aynı)."]
open("result/audit/dc_spectrum.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
