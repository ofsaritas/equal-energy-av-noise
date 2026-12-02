"""AVE (Tian ve ark., ECCV 2018) ön işleme; CREMA-D ile aynı çıktı biçimi (prep_cremad.py), böylece aynı ağ ve eğitim kodu kullanılır.
Görev: klip düzeyinde sınıflandırma, etiket = olay kategorisi (28 sınıf). Bölme: AVE'nin kendi trainSet/valSet/testSet.txt dosyaları
  (HuggingFace UnFaZeD07/AVE-Dataset kopyası). Girdi: <kök>/videos/<VideoID>.mp4 (zip açılmış).
Ses: klibin ortasındaki 3 sn (merkez +-1.5 sn) -> mono, 22050 Hz -> STFT(n_fft=512, hop=353, hann) -> log(|S|+1e-7) -> (257,188) float16
Görüntü: aynı 3 sn penceresinin başı, ortası, sonu (t = merkez-1.5, merkez, merkez+1.5 sn) kareleri, tüm kare 224x224'e yeniden boyutlanır, RGB uint8.
NOT: olay başlangıç/bitiş zamanları (Annotations) kullanılmaz; 3 sn'lik merkez penceresi olay dışında kalabilir (etiket klip düzeyindedir).
Çıktı: <out>/audio_spec.npy, frames.npy, labels.npy, split.npy (0 train, 1 valid, 2 test), names.txt, classes.txt, meta.json
Kullanım: prep_ave.py <ave_kökü> <out>
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
import cv2
import av
import torch

SR = 22050
WIN = 3.0


def audio_feat(path, t0):
    with av.open(path) as c:
        st = c.streams.audio[0]
        rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
        chunks = []
        for fr in c.decode(st):
            for o in rs.resample(fr) or []:
                chunks.append(o.to_ndarray().reshape(-1))
        o = rs.resample(None)
        for x in o or []:
            chunks.append(x.to_ndarray().reshape(-1))
    x = np.concatenate(chunks).astype(np.float32)
    a = int(round(t0 * SR))
    x = x[a:a + int(WIN * SR)]
    if len(x) < int(WIN * SR):
        x = np.tile(x, 3)[: int(WIN * SR)]
    x = np.clip(x, -1.0, 1.0)
    s = torch.stft(torch.from_numpy(x), n_fft=512, hop_length=353, window=torch.hann_window(512),
                   center=True, pad_mode="constant", return_complex=True)
    return np.log(s.abs().numpy() + 1e-7).astype(np.float16)


def video_feat(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    t0 = max(0.0, dur / 2 - WIN / 2)
    out = []
    for t in (t0, t0 + WIN / 2, t0 + WIN):
        idx = min(int(round(t * fps)), max(n - 1, 0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if not ok:
            if out:
                out.append(out[-1]); continue
            cap.release()
            return None, fps, n, t0
        out.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA))
    cap.release()
    return np.stack(out), fps, n, t0


def work(args):
    root, vid = args
    path = os.path.join(root, "videos", vid + ".mp4")
    try:
        v, fps, n, t0 = video_feat(path)
        if v is None:
            return vid, None, None, fps, n, "video"
        a = audio_feat(path, t0)
        return vid, a, v, fps, n, None
    except Exception as e:  # noqa
        return vid, None, None, 0, 0, repr(e)[:80]


def main():
    root, out = sys.argv[1:3]
    cats, names = set(), {}
    for sp, f in ((0, "trainSet.txt"), (1, "valSet.txt"), (2, "testSet.txt")):
        for line in open(os.path.join(root, f), encoding="utf-8"):
            cat, vid = line.strip().split("&")[:2]
            cats.add(cat)
            names.setdefault(vid, []).append((cat, sp))
    classes = {c: i for i, c in enumerate(sorted(cats))}
    rows = [(vid, classes[cat], sp) for sp, f in ((0, "trainSet.txt"), (1, "valSet.txt"), (2, "testSet.txt"))
            for cat, vid in (l.strip().split("&")[:2] for l in open(os.path.join(root, f), encoding="utf-8"))]
    n_all = len(rows)
    rows = [r for r in rows if len(names[r[0]]) == 1]  # birden çok olayla listelenen videolar (bölme sızıntısı / belirsiz etiket) çıkarılır
    n_multi = n_all - len(rows)
    with Pool(8) as p:
        res = p.map(work, [(root, r[0]) for r in rows], chunksize=16)
    keep = [i for i, r in enumerate(res) if r[1] is not None]
    bad = [(res[i][0], res[i][5]) for i in range(len(res)) if res[i][1] is None]
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "audio_spec.npy"), np.stack([res[i][1] for i in keep]))
    np.save(os.path.join(out, "frames.npy"), np.stack([res[i][2] for i in keep]))
    np.save(os.path.join(out, "labels.npy"), np.array([rows[i][1] for i in keep], dtype=np.int64))
    np.save(os.path.join(out, "split.npy"), np.array([rows[i][2] for i in keep], dtype=np.int64))
    open(os.path.join(out, "names.txt"), "w").write("\n".join(rows[i][0] for i in keep))
    open(os.path.join(out, "classes.txt"), "w", encoding="utf-8").write("\n".join(f"{i}\t{c}" for c, i in classes.items()))
    dup = {v: l for v, l in names.items() if len({sp for _, sp in l}) > 1 or len({c for c, _ in l}) > 1}
    meta = {"n": len(keep), "n_listed": n_all, "removed_multi_listed_entries": n_multi, "unreadable": bad, "n_classes": len(classes),
            "videos_in_several_lists_or_classes": len(dup),
            "split_counts": {s: int(sum(rows[i][2] == s for i in keep)) for s in (0, 1, 2)},
            "fps": sorted({round(r[3], 2) for r in res if r[3]})}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
