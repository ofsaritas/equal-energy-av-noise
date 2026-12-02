"""VGGSound-30 ön işleme (AVE/CREMA-D ile aynı çıktı biçimi; prep_ave.py ile aynı ses/görüntü adımları).
Veri: HF Loie/VGGSound (vggsound_00..19.tar.gz, toplam ~338 GB; diske yazılmaz, curl | tar akışıyla okunur) + resmi vggsound.csv.
Sınıf seçimi (önceden belirlenmiş kural, veriye bakılmadan): csv'de en çok klibi olan 30 sınıf (eşitlikte alfabetik) -> 30 x 1050 = 31 500 klip
  (30 000 train, 1 500 test, csv'nin kendi bölmesi). Valid: train'in rastgele %10'u (tohum 0).
Ses: klibin ortasındaki 3 sn, mono 22050 Hz, STFT(n_fft=512, hop=353) -> log(|S|+1e-7) -> (257,188) float16.
Görüntü: aynı pencerenin başı, ortası, sonu karesi, 224x224 RGB uint8.
Kullanım: prep_vgg.py <csv> <out_dir> [işçi_sayısı=6]     # önce parçalar out/part_XX.npz, sonra merge
"""
import csv, collections, io, json, os, subprocess, sys, tarfile
from multiprocessing import Pool
import numpy as np
import cv2
import av
import torch

SR = 22050
WIN = 3.0
URL = "https://huggingface.co/datasets/Loie/VGGSound/resolve/main/vggsound_{:02d}.tar.gz"
NCLS = 30


def select(csv_path):
    rows = list(csv.reader(open(csv_path, encoding="utf-8")))
    cnt = collections.Counter(r[2] for r in rows)
    top = sorted(cnt, key=lambda l: (-cnt[l], l))[:NCLS]
    cid = {l: i for i, l in enumerate(sorted(top))}
    sel = {f"{r[0]}_{int(r[1]):06d}": (cid[r[2]], 0 if r[3] == "train" else 2) for r in rows if r[2] in cid}
    return sel, cid


def audio_feat(data, t0):
    with av.open(io.BytesIO(data)) as c:
        st = c.streams.audio[0]
        rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
        ch = []
        for fr in c.decode(st):
            for o in rs.resample(fr) or []:
                ch.append(o.to_ndarray().reshape(-1))
        for o in rs.resample(None) or []:
            ch.append(o.to_ndarray().reshape(-1))
    x = np.concatenate(ch).astype(np.float32)
    a = int(round(t0 * SR))
    x = x[a:a + int(WIN * SR)]
    if len(x) < int(WIN * SR):
        x = np.tile(x, 3)[: int(WIN * SR)]
    x = np.clip(x, -1.0, 1.0)
    s = torch.stft(torch.from_numpy(x), n_fft=512, hop_length=353, window=torch.hann_window(512),
                   center=True, pad_mode="constant", return_complex=True)
    return np.log(s.abs().numpy() + 1e-7).astype(np.float16)


def video_feat(data):
    with av.open(io.BytesIO(data)) as c:
        vs = c.streams.video[0]
        dur = float(c.duration) / av.time_base if c.duration else 10.0
        t0 = max(0.0, dur / 2 - WIN / 2)
        targets = [t0, t0 + WIN / 2, t0 + WIN]
        out = []
        last = None
        for fr in c.decode(vs):
            t = float(fr.time) if fr.time is not None else 0.0
            last = fr
            while len(out) < 3 and t >= targets[len(out)] - 1e-6:
                out.append(cv2.resize(fr.to_ndarray(format="rgb24"), (224, 224), interpolation=cv2.INTER_AREA))
            if len(out) == 3:
                break
        while len(out) < 3 and last is not None:
            out.append(cv2.resize(last.to_ndarray(format="rgb24"), (224, 224), interpolation=cv2.INTER_AREA))
    return np.stack(out), t0


def shard(args):
    i, csv_path, out = args
    path = os.path.join(out, f"part_{i:02d}.npz")
    if os.path.exists(path):
        return i, "skip", 0, 0
    sel, _ = select(csv_path)
    for attempt in range(4):
        names, A, V, Y, S, bad = [], [], [], [], [], []
        p = subprocess.Popen(["curl", "-sL", "--fail", URL.format(i)], stdout=subprocess.PIPE, bufsize=1 << 22)
        try:
            with tarfile.open(fileobj=p.stdout, mode="r|gz") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    key = os.path.basename(m.name)[:-4]
                    if key not in sel:
                        continue
                    data = tf.extractfile(m).read()
                    try:
                        v, t0 = video_feat(data)
                        a = audio_feat(data, t0)
                    except Exception as e:  # noqa
                        bad.append((key, repr(e)[:60]))
                        continue
                    names.append(key); A.append(a); V.append(v); Y.append(sel[key][0]); S.append(sel[key][1])
            p.stdout.close(); p.wait()
            if p.returncode not in (0, None):
                raise RuntimeError(f"curl {p.returncode}")
            break
        except Exception as e:  # noqa
            p.kill()
            if attempt == 3:
                return i, "FAILED " + repr(e)[:80], len(names), len(bad)
    tmp = path + ".tmp.npz"
    np.savez(tmp, names=np.array(names), audio=np.stack(A), frames=np.stack(V), labels=np.array(Y), split=np.array(S))
    os.replace(tmp, path)
    json.dump(bad, open(os.path.join(out, f"part_{i:02d}.bad.json"), "w"))
    return i, "ok", len(names), len(bad)


def merge(csv_path, out):
    sel, cid = select(csv_path)
    avail = [i for i in range(20) if os.path.exists(os.path.join(out, f"part_{i:02d}.npz"))]
    parts = [np.load(os.path.join(out, f"part_{i:02d}.npz")) for i in avail]
    names = np.concatenate([p["names"] for p in parts])
    order = np.argsort(names)  # deterministik sıra
    lab = np.concatenate([p["labels"] for p in parts])[order]
    sp = np.concatenate([p["split"] for p in parts])[order]
    rng = np.random.default_rng(0)
    tr = np.where(sp == 0)[0]
    sp[rng.choice(tr, size=len(tr) // 10, replace=False)] = 1
    np.save(os.path.join(out, "labels.npy"), lab.astype(np.int64))
    np.save(os.path.join(out, "split.npy"), sp.astype(np.int64))
    open(os.path.join(out, "names.txt"), "w").write("\n".join(names[order]))
    open(os.path.join(out, "classes.txt"), "w", encoding="utf-8").write("\n".join(f"{i}\t{c}" for c, i in cid.items()))
    for key in ("audio", "frames"):
        arr = np.concatenate([p[key] for p in parts])[order]
        np.save(os.path.join(out, "audio_spec.npy" if key == "audio" else "frames.npy"), arr)
        del arr
    miss = len(sel) - len(names)
    meta = {"parts_used": avail, "parts_missing": [i for i in range(20) if i not in avail], "n": int(len(names)), "n_selected_in_csv": len(sel), "missing_or_unreadable": int(miss),
            "split_counts": {s: int((sp == s).sum()) for s in (0, 1, 2)}, "n_classes": len(cid)}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    csv_path, out = sys.argv[1:3]
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    os.makedirs(out, exist_ok=True)
    with Pool(nw) as pool:
        for r in pool.imap_unordered(shard, [(i, csv_path, out) for i in range(20)]):
            print(r, flush=True)
    if all(os.path.exists(os.path.join(out, f"part_{i:02d}.npz")) for i in range(20)):
        merge(csv_path, out)
