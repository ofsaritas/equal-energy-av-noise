"""Kaydedilmiş Katman 1 checkpoint'leri için ortak (eşzamanlı) ve waveform bozulma değerlendirmesi. TANI/KEŞİF: test kümeleri görüldü; koşullar sonuç görülmeden
PROTOCOL_LOCK.md'de (3 Aralık 2026) sabitlendi.
  python -I kod/sipn/ckpt_robust_eval.py joint <avmnist|ave|cremad> <yöntem> <seed>  -> result/v2_<ds>/jointeval/<yöntem>_s<seed>.json
  python -I kod/sipn/ckpt_robust_eval.py wave  cremad <yöntem> <seed>               -> result/v2_cremad/waveeval/<yöntem>_s<seed>.json
Ortak koşullar (iki modalite aynı anda): J1 img_std.3+aud_std.3; J2 .5+.5; J3 img_blur2+aud_pink.5; J4 img_pink.5+aud_std.5; J5 img_blur1+aud_pink.3; J6 img_std.3+aud_pink.5.
Waveform (yalnız CREMA-D; ham wav var): beyaz ve pembe gürültü, sinyal-gürültü oranı 20/10/0 dB (dalga biçimi düzeyinde, 22.05 kHz, 3 sn kırpılmış/döşenmiş sinyalin rms'ine göre), sonra STFT; görüntü temiz."""
import sys, os, json, argparse
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "audit"))
import numpy as np
import torch
import train as T
from data import load_avmnist, load_cremad, cremad_inputs
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

JOINT = {"J1": dict(img_std=0.3, aud_std=0.3), "J2": dict(img_std=0.5, aud_std=0.5), "J3": dict(img_blur=2.0, aud_pink=0.5),
         "J4": dict(img_pink=0.5, aud_std=0.5), "J5": dict(img_blur=1.0, aud_pink=0.3), "J6": dict(img_std=0.3, aud_pink=0.5)}
SNRS = (20, 10, 0)
CFG = {"avmnist": ("dataset/avmnist_indirme/avmnist", "none"), "cremad": ("dataset/cremad_islenmis", "img"), "ave": ("dataset/ave_islenmis", "img")}
SR = 22050


def load_net(ds, method, seed):
    os.environ.setdefault("TORCH_HOME", os.path.abspath("dataset/pretrained"))
    dev = "cuda"
    bargs = argparse.Namespace(dataset=ds, method="attn_none", d_model=128, layers=2, heads=4, pretrained=CFG[ds][1], k=4)
    net = T.build(bargs).to(dev)
    ck = f"result/v2_{ds}/ckpt/{method}_s{seed}.pt"
    net.load_state_dict(torch.load(ck, map_location=dev, weights_only=True)); net.eval()
    return net, dev


def pink_wave(n, rng):
    f = np.fft.rfft(rng.standard_normal(n))
    k = np.arange(len(f)); k[0] = 1
    x = np.fft.irfft(f / np.sqrt(k), n)
    return (x / (x.std() + 1e-12)).astype(np.float32)


def wave_spec(path, snr_db, kind, rng):
    sr, x = wavfile.read(path)
    if x.ndim > 1: x = x.mean(1)
    x = x.astype(np.float32) / 32768.0 if x.dtype == np.int16 else x.astype(np.float32)
    if sr != SR:
        g = gcd(sr, SR); x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    x = np.tile(x, 3)[: SR * 3]
    p = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
    nz = rng.standard_normal(len(x)).astype(np.float32) if kind == "white" else pink_wave(len(x), rng)
    x = x + nz * (p / (10 ** (snr_db / 20)))
    x = np.clip(x, -1.0, 1.0)
    s = torch.stft(torch.from_numpy(x), n_fft=512, hop_length=353, window=torch.hann_window(512), center=True, pad_mode="constant", return_complex=True)
    return np.log(s.abs().numpy() + 1e-7).astype(np.float16)


@torch.no_grad()
def run(mode, ds, method, seed):
    sub = "jointeval" if mode == "joint" else "waveeval"
    out = f"result/v2_{ds}/{sub}/{method}_s{seed}.json"
    if os.path.exists(out): return
    net, dev = load_net(ds, method, seed)
    data_dir = CFG[ds][0]
    if ds == "avmnist":
        data = load_avmnist(data_dir, dev)
    else:
        data = load_cremad(data_dir, dev); T.PREP = cremad_inputs
    res = {"method": method, "seed": seed, "dataset": ds, "mode": mode, "conds": {}}
    if mode == "joint":
        for name, kw in JOINT.items():
            res["conds"][name] = T.evaluate(net, data["test"], **kw)["fused"]
    else:
        names = [l.strip() for l in open(f"{data_dir}/names.txt", encoding="utf-8") if l.strip()]
        split = np.load(f"{data_dir}/split.npy")
        tnames = [n for n, s in zip(names, split) if s == 2]
        fr, sp, y = data["test"]
        assert len(tnames) == len(y)
        for kind in ("white", "pink"):
            for snr in SNRS:
                rng = np.random.default_rng(4321)  # tüm modellerde aynı gürültü
                spec = np.stack([wave_spec(f"dataset/cremad_indirme/CREMA-D/AudioWAV/{n}.wav", snr, kind, rng) for n in tnames])
                st = (fr, torch.from_numpy(spec).to(dev), y)
                res["conds"][f"{kind}{snr}"] = T.evaluate(net, st)["fused"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print("ok", out)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
