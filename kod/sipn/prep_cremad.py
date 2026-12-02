"""CREMA-D ön işleme (OGM-GE CramedDataset.py'ye yakın, birebir değil).

Ses (OGM-GE ile aynı adımlar, farklı kütüphane):
  wav -> float [-1,1] -> 22050 Hz'e yeniden örnekleme (scipy resample_poly; OGM-GE librosa kullanır)
  -> 3 sn'ye döşe ve kırp -> [-1,1] kırp -> STFT(n_fft=512, hop=353, hann, center, sabit dolgu)
  -> log(|S| + 1e-7) -> (257, 188), float16
Görüntü: .flv dosyasından t = 0, 1, 2 sn'deki kareler (saniyede 1 kare), tüm kare 224x224'e
  yeniden boyutlanır (OGM-GE test dönüşümü gibi), RGB uint8. OGM-GE'nin kare çıkarma betiği
  okunamadı (404); kare zamanları bizim seçimimiz.
Bölme: OGM-GE train.csv / test.csv. Valid = train.csv'nin rastgele %10'u (tohum 0, klip düzeyinde).
Çıktı: <out>/audio_spec.npy, frames.npy, labels.npy, split.npy (0 train, 1 valid, 2 test), names.txt, meta.json
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
import cv2
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

CLASSES = {"NEU": 0, "HAP": 1, "SAD": 2, "FEA": 3, "DIS": 4, "ANG": 5}  # OGM-GE class_dict
SR = 22050


def audio_feat(path):
    sr, x = wavfile.read(path)
    if x.ndim > 1:
        x = x.mean(1)
    x = x.astype(np.float32) / 32768.0 if x.dtype == np.int16 else x.astype(np.float32)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    x = np.tile(x, 3)[: SR * 3]
    x = np.clip(x, -1.0, 1.0)
    s = torch.stft(torch.from_numpy(x), n_fft=512, hop_length=353, window=torch.hann_window(512),
                   center=True, pad_mode="constant", return_complex=True)
    return np.log(s.abs().numpy() + 1e-7).astype(np.float16), sr, len(x)


def video_feat(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for t in (0, 1, 2):
        idx = min(int(round(t * fps)), max(n - 1, 0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if not ok:
            if out:
                out.append(out[-1]); continue
            cap.release()
            return None, fps, n
        out.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA))
    cap.release()
    return np.stack(out), fps, n


def work(args):
    root, name = args
    a, sr, _ = audio_feat(os.path.join(root, "AudioWAV", name + ".wav"))
    v, fps, n = video_feat(os.path.join(root, "VideoFlash", name + ".flv"))
    return name, a, v, sr, fps, n


def main():
    root, split_dir, out = sys.argv[1:4]
    rows = []
    for sp, f in ((0, "train.csv"), (2, "test.csv")):
        for line in open(os.path.join(split_dir, f)):
            name, lab = line.strip().split(",")
            rows.append((name, CLASSES[lab], sp))
    rng = np.random.default_rng(0)
    tr = [i for i, r in enumerate(rows) if r[2] == 0]
    for i in rng.choice(tr, size=len(tr) // 10, replace=False):
        rows[i] = (rows[i][0], rows[i][1], 1)
    with Pool(16) as p:
        res = p.map(work, [(root, r[0]) for r in rows], chunksize=32)
    bad = [r[0] for r in res if r[2] is None]
    keep = [i for i, r in enumerate(res) if r[2] is not None]
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "audio_spec.npy"), np.stack([res[i][1] for i in keep]))
    np.save(os.path.join(out, "frames.npy"), np.stack([res[i][2] for i in keep]))
    np.save(os.path.join(out, "labels.npy"), np.array([rows[i][1] for i in keep], dtype=np.int64))
    np.save(os.path.join(out, "split.npy"), np.array([rows[i][2] for i in keep], dtype=np.int64))
    open(os.path.join(out, "names.txt"), "w").write("\n".join(rows[i][0] for i in keep))
    meta = {"n": len(keep), "unreadable_video": bad,
            "wav_sr": sorted({int(r[3]) for r in res}), "video_fps": sorted({round(r[4], 2) for r in res}),
            "video_frames_min_max": [min(r[5] for r in res), max(r[5] for r in res)],
            "split_counts": {s: int(sum(rows[i][2] == s for i in keep)) for s in (0, 1, 2)}}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
