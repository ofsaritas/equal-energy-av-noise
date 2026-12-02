"""Kesin gerçek-uzay enerjili girdi gürültüsü + SAEEN (Sensitivity-Aware Equal-Energy Noise) eğitimi.
PROTOCOL_LOCK.md (2 Aralık 2026) ile yazıldı; train.py'ye dokunmaz, onun veri/ağ/değerlendirme kodunu yeniden kullanır.

Yöntemler (hepsi attn_none ağı + eğitimde girdi gürültüsü; çıkarımda gürültü kapalı; hedef rms = s * rms(x), s ~ U(0, sigma_max)):
  ex_rand        pi = pi_white (gerçek uzayda beyaz gürültünün bant payı)               [kontrol]
  ex_rsn         pi ~ Dirichlet(1) örnek başına                                         [kontrol]
  ex_spec        pi = örneğin bant gücü payı                                             [kontrol]
  ex_low         pi = 0.5*[1,0,0,0] + 0.5*pi_white (sabit düşük-bant yoğun kural)        [kontrol]
  saeen_static   warm-up sonrası bir kez bant duyarlılığı ölç, pi = (1-a) pi_white + a p, dondur
  saeen_dynamic  warm-up sonrası her --dyn_every epoch'ta ölç, EMA 0.9
  saeen_shuffle  saeen_static ile aynı, ama p bantlar arasında karıştırılmış                [kontrol]
Duyarlılık S[m,k] = ort. (CE(x_m + delta_k) - CE(x)) ; delta_k yalnız bant k'da, 3 şiddet {0.25,0.5,0.75} * rms(x), eval modu, gradyan yok.
Kalibrasyon örnekleri eğitim kümesinden (sabit rastgele --calib_n örnek; eğitimde de kullanılır, böylece tüm yöntemlerde eğitim örneği sayısı eşit); test/valid kullanılmaz.
"""
import argparse, copy, hashlib, json, math, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "audit"))
import train as T  # noqa: E402
from data import load_avmnist, load_cremad, cremad_inputs, batches  # noqa: E402
from exact_energy import exact_noise, band_energy_share, white_pi, radial_bands  # noqa: E402

MODS = T.MODS
K = 4
METHODS = ("ex_rand", "ex_rsn", "ex_spec", "ex_low", "saeen_static", "saeen_dynamic", "saeen_shuffle",
           "ascn_lin", "ascn_const", "ascn_inv", "xm_full", "xm_mod", "xm_rev", "ex_dc", "ex_lowac", "ex_high", "ex_nolow",
           "saeen_dir", "ex_rsn_w")
XM = ("xm_full", "xm_mod", "xm_rev")
DYN_PROBE = ("saeen_dynamic", "ascn_lin", "ascn_const", "ascn_inv")
PROBE = ("saeen_static", "saeen_dynamic", "saeen_shuffle", "saeen_dir") + DYN_PROBE[1:] + XM


def code_hash():
    h = hashlib.sha256()
    for f in ("data.py", "models.py", "models_cremad.py", "models_attn.py", "train.py", "train_v2.py", "../audit/exact_energy.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


@torch.no_grad()
def band_sensitivity(net, calib, prep, strengths=(0.25, 0.5, 0.75), seed=0, bs=500):
    """S[m,k] ve standart hata; net eval modunda (BN/dropout sabit), ağırlıklar değişmez."""
    was_training = net.training
    net.eval()
    g = torch.Generator(device=calib[0].device).manual_seed(seed)
    img, aud, y = calib
    S = {a: torch.zeros(K) for a in MODS}
    SE = {a: torch.zeros(K) for a in MODS}
    def ce(i, a):
        mp = net.maps(i, a)
        return F.cross_entropy(net.fusion(mp), y_b, reduction="none")
    deltas = {(m, k): [] for m in MODS for k in range(K)}
    for i0 in range(0, len(y), bs):
        i_b, a_b = prep(img[i0:i0 + bs], aud[i0:i0 + bs], False)  # eval ön işlemi (CREMA-D/AVE: orta kare, normalizasyon)
        y_b = y[i0:i0 + bs]
        base = ce(i_b, a_b)
        for m in MODS:
            x = i_b if m == "img" else a_b
            for k in range(K):
                pi = torch.zeros(len(y_b), K, device=x.device)
                pi[:, k] = 1.0
                acc = 0.0
                for s0 in strengths:
                    d = exact_noise(x, pi, torch.full((len(y_b),), s0, device=x.device), K, gen=g)
                    acc = acc + ce(d + x, a_b) - base if m == "img" else acc + ce(i_b, d + x) - base
                deltas[(m, k)].append((acc / len(strengths)).cpu())
    for m in MODS:
        for k in range(K):
            v = torch.cat(deltas[(m, k)])
            S[m][k] = v.mean()
            SE[m][k] = v.std() / math.sqrt(len(v))
    net.train(was_training)
    return S, SE


def p_from_S(S, white, alpha, eps=1e-4):
    pos = S.clamp_min(0)
    if pos.sum() < 1e-6:  # tüm duyarlılıklar sıfır/negatif: beyaza dön
        return white.clone(), True
    p = (pos + eps) / (pos + eps).sum()
    return (1 - alpha) * white + alpha * p, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--dataset", choices=["avmnist", "cremad", "ave", "vgg"], default="avmnist")
    ap.add_argument("--opt", choices=["adam", "sgd"], default="adam")  # cremad/ave: train.py final ayarları (sgd, wd 1e-4, StepLR 35, bs 64, 50 epoch, pretrained img)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--lr_step", type=int, default=0)
    ap.add_argument("--probe_bs", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sigma_max", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.5)  # Cross-Modal SAEEN bütçe gücü
    ap.add_argument("--save_ckpt", type=int, default=1)
    ap.add_argument("--warm_frac", type=float, default=0.1)
    ap.add_argument("--dyn_every", type=int, default=5)
    ap.add_argument("--ema", type=float, default=0.9)
    ap.add_argument("--calib_n", type=int, default=2048)
    # AttnNet ve T.build için sabit varsayılanlar (final deneylerle aynı)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--pretrained", choices=["none", "img", "both"], default="none")
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()
    if os.environ.get("GPU_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_FRAC"]))

    dev = "cuda"
    torch.manual_seed(args.seed)
    if args.dataset == "avmnist":
        data = load_avmnist(args.data, dev)
    else:
        data = load_cremad(args.data, dev, store="cpu" if args.dataset == "vgg" else "gpu")  # VGGSound-30: veri CPU belleğinde
        T.PREP = cremad_inputs
    prep = T.PREP
    bargs = argparse.Namespace(**{**vars(args), "method": "attn_none"})
    net = T.build(bargs).to(dev)
    if args.opt == "sgd":
        opt = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    else:
        opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, args.lr_step, 0.1) if args.lr_step > 0 else None
    order = torch.Generator(device=dev).manual_seed(args.seed)
    ng = torch.Generator(device=dev).manual_seed(args.seed + 10_000)  # gürültü RNG akışı ayrı (eşli tohum için)
    cg = torch.Generator(device="cpu").manual_seed(args.seed + 20_000)
    tr_i, tr_a, tr_y = data["train"]
    ci = torch.randperm(len(tr_y), generator=cg)[:args.calib_n].to(dev)
    cd = tr_i.device  # VGGSound-30'da görüntü/ses CPU'da: indeksle, sonra GPU'ya taşı
    calib = (tr_i[ci.to(cd)].to(dev), tr_a[ci.to(cd)].to(dev), tr_y[ci])
    shuf = {a: torch.randperm(K, generator=cg) for a in MODS}
    ex_i, ex_a = prep(tr_i[:2], tr_a[:2], False)  # ön işlenmiş girdi boyutu (gürültü ön işlemden sonra eklenir)
    white = {a: white_pi(*ex_i.shape[2:], K) if a == "img" else white_pi(*ex_a.shape[2:], K) for a in MODS}
    white = {a: v.to(dev) for a, v in white.items()}
    warm = max(1, round(args.warm_frac * args.epochs))
    pi_cur = {a: white[a].clone() for a in MODS}
    S_ema, S_last, probe_time, probes = {a: None for a in MODS}, None, 0.0, 0
    fargs = argparse.Namespace(**{**vars(args), "method": "attn_none", "in_drop": 0.0, "lam_kl": 0.0, "p_attn": 0.1, "rho_src": "conf"})

    log, best, best_state, t0 = [], -1, None, time.time()
    m = args.method
    ramp_end = max(warm + 1, round(0.8 * args.epochs))

    def alpha_lin(e):  # ASCN ana schedule (doğrusal): warm-up'ta 0, %10'dan %80'e doğrusal 0 -> alpha, son %20 sabit
        return args.alpha * min(1.0, max(0.0, (e - warm) / (ramp_end - warm)))

    post = list(range(warm, args.epochs))
    alpha_const = sum(alpha_lin(e) for e in post) / len(post)  # ascn_const: aynı zaman-ortalaması alpha

    def alpha_at(e):
        if m == "ascn_lin": return alpha_lin(e)
        if m == "ascn_const": return alpha_const
        if m == "ascn_inv": return alpha_lin(warm + (args.epochs - 1 - e))  # ters curriculum: aynı değerler ters sırada
        return args.alpha

    beta_cur = {a: 1.0 for a in MODS}
    for ep in range(args.epochs):
        info = {}
        probe_now = False
        if m in PROBE and ep >= warm:
            probe_now = ((ep - warm) % args.dyn_every == 0) if m in DYN_PROBE else (ep == warm)
        if probe_now:
            t1 = time.time()
            S, SE = band_sensitivity(net, calib, prep, seed=args.seed + 30_000 + ep, bs=args.probe_bs)
            torch.cuda.synchronize()
            probe_time += time.time() - t1
            probes += 1
            for a in MODS:
                S_ema[a] = S[a] if (S_ema[a] is None or m not in DYN_PROBE) else args.ema * S_ema[a] + (1 - args.ema) * S[a]
            info["S"] = {a: S[a].tolist() for a in MODS}
            info["S_se"] = {a: SE[a].tolist() for a in MODS}
        if m in PROBE and ep >= warm and S_ema["img"] is not None:
            al = alpha_at(ep)
            info["alpha"] = al
            for a in MODS:
                if m in ("xm_mod", "xm_rev"):
                    pi_cur[a] = white[a].clone() if m == "xm_mod" else p_from_S(S_ema[a].to(dev), white[a], al)[0]
                    fb = False
                else:
                    pi_cur[a], fb = p_from_S(S_ema[a].to(dev), white[a], al)
                if m == "saeen_shuffle" and not fb:
                    pi_cur[a] = (1 - al) * white[a] + al * (pi_cur[a] - (1 - al) * white[a]).div(al)[shuf[a].to(dev)]
                info.setdefault("fallback_white", {})[a] = fb
            if m in XM:  # modaliteler arası bütçe: beta_m = 2((1-g)/2 + g q_m), toplam 2; xm_rev: bütçeler yer değiştirir (ters kontrol)
                Sm = torch.stack([S_ema[a].mean() for a in MODS]).clamp_min(0)
                q = (Sm + 1e-4) / (Sm + 1e-4).sum() if Sm.sum() > 1e-6 else torch.full((len(MODS),), 1.0 / len(MODS))
                bm = 2 * ((1 - args.gamma) / 2 + args.gamma * q)
                if m == "xm_rev": bm = bm.flip(0)
                beta_cur = {a: float(bm[i]) for i, a in enumerate(MODS)}
                info["beta"] = dict(beta_cur)
        tot, nb, er = 0.0, 0, {a: [] for a in MODS}
        for img, aud, y in batches(data["train"], args.bs, shuffle=True, generator=order):
            img, aud = prep(img, aud, True)
            x = {"img": img, "aud": aud}
            for a in MODS:
                b = len(y)
                s = args.sigma_max * torch.rand(b, device=dev, generator=ng)
                bt = torch.full((b,), beta_cur[a], device=dev) if (m in XM and ep >= warm) else None
                if m == "ex_dc":
                    rms_x = x[a].pow(2).mean(dim=(1, 2, 3)).sqrt()
                    u = torch.randn(b, x[a].shape[1], 1, 1, device=dev, generator=ng)
                    u = u / u.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-12)
                    d = (s * rms_x)[:, None, None, None] * u.expand_as(x[a])  # tüm enerji DC'de (kanal başına sabit kayma)
                else:
                    if m == "ex_rand" or ((m in PROBE or m == "ex_rsn_w") and ep < warm):
                        pi = white[a][None].expand(b, K)
                    elif m in ("ex_rsn_w", "saeen_dir"):  # Dirichlet(c * pi_ort), toplam yoğunluk 4: ex_rsn_w -> Dirichlet(1,1,1,1); saeen_dir -> Dirichlet(4 * pi_SAEEN)
                        conc = torch.ones(b, K, device=dev) if m == "ex_rsn_w" else 4.0 * pi_cur[a][None].expand(b, K)
                        gm = torch._standard_gamma(conc)  # global RNG (tohumlu)
                        pi = gm / gm.sum(1, keepdim=True).clamp_min(1e-12)
                    elif m == "ex_rsn":
                        e = -torch.log(torch.rand(b, K, device=dev, generator=ng).clamp_min(1e-12))
                        pi = e / e.sum(1, keepdim=True)
                    elif m == "ex_spec":
                        pi = band_energy_share(x[a], K).float()
                    elif m == "ex_low":
                        pi = (0.5 * torch.tensor([1.0, 0, 0, 0], device=dev) + 0.5 * white[a])[None].expand(b, K)
                    elif m == "ex_high":
                        pi = (0.5 * torch.tensor([0, 0, 0, 1.0], device=dev) + 0.5 * white[a])[None].expand(b, K)
                    elif m == "ex_nolow":  # düşük bandı (DC dahil) dışlayan sabit kural
                        w2 = white[a].clone(); w2[0] = 0
                        pi = (w2 / w2.sum())[None].expand(b, K)
                    elif m == "ex_lowac":  # yalnız en düşük bant, DC çıkarılmış
                        pi = torch.tensor([1.0, 0, 0, 0], device=dev)[None].expand(b, K)
                    else:
                        pi = pi_cur[a][None].expand(b, K)
                    d = exact_noise(x[a], pi, s, K, beta=bt, gen=ng)
                    if m == "ex_lowac":
                        tg = s * x[a].pow(2).mean(dim=(1, 2, 3)).sqrt()
                        d = d - d.mean(dim=(2, 3), keepdim=True)
                        d = d * (tg / d.pow(2).mean(dim=(1, 2, 3)).sqrt().clamp_min(1e-12))[:, None, None, None]
                if nb % 10 == 0:  # gerçek uygulanan enerji oranı; 1'den >%0.1 sapma = protokol ihlali -> koşu durdurulur (sessiz yanlış enerjiyle eğitilmesin)
                    tgt = s * x[a].pow(2).mean(dim=(1, 2, 3)).sqrt() * (bt.sqrt() if bt is not None else 1.0)
                    okm = tgt > 1e-8  # s = 0 (veya rms(x) = 0) örneklerinde protokol gereği delta = 0: oran denetimine alınmaz
                    rr = (d.pow(2).mean(dim=(1, 2, 3)).sqrt() / tgt.clamp_min(1e-12))[okm].mean().item() if bool(okm.any()) else 1.0
                    if not (abs(rr - 1.0) < 1e-3):
                        raise RuntimeError(f"ENERJI_ORANI_IHLALI mod={a} ep={ep} nb={nb} oran={rr}")
                    er[a].append(rr)
                x[a] = x[a] + d
            loss, logits, u, kl = T.forward_train_attn(net, x["img"], x["aud"], y, fargs, None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        if sched is not None:
            sched.step()
        va = T.evaluate(net, data["valid"])
        info.update({"epoch": ep, "train_loss": tot / nb, "valid": va, "pi": {a: pi_cur[a].tolist() for a in MODS},
                     "energy_ratio_mean": {a: sum(er[a]) / max(1, len(er[a])) for a in MODS}})
        log.append(info)
        print(f"[{m} s{args.seed}] ep{ep} loss {tot/nb:.4f} valid {va['fused']:.4f} pi_img {[round(v, 3) for v in pi_cur['img'].tolist()]} E-ratio {info['energy_ratio_mean']['img']:.5f}", flush=True)
        if va["fused"] > best:
            best, best_state = va["fused"], copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    ckpt = None
    if args.save_ckpt:
        ckpt = os.path.join(os.path.dirname(args.out) or ".", "ckpt", os.path.basename(args.out).replace(".json", ".pt"))
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in best_state.items()}, ckpt)  # en iyi (eğitim-içi doğrulama) epoch ağırlıkları
    ev = lambda **kw: T.evaluate(net, data["test"], **kw)
    res = {"method": m, "seed": args.seed, "status": "PILOT" if 100 <= args.seed < 200 else ("CONFIRMATORY" if args.seed >= 200 else "OTHER"),
           "args": vars(args), "code_sha256_16": code_hash(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
           "train_seconds": time.time() - t0, "probe_seconds": probe_time, "n_probes": probes, "best_valid_fused": best,
           "best_epoch": max(range(len(log)), key=lambda i: log[i]["valid"]["fused"]),
           "test_clean": ev(),
           "test_aud_noise": {s: ev(aud_std=s) for s in (0.1, 0.3, 0.5)},
           "test_img_noise": {s: ev(img_std=s) for s in (0.1, 0.3, 0.5)},
           "test_drop_img": ev(drop="img"), "test_drop_aud": ev(drop="aud"),
           "test_img_blur": {s: ev(img_blur=s) for s in (1.0, 2.0)},
           "test_img_pink": {s: ev(img_pink=s) for s in (0.3, 0.5)},
           "test_aud_pink": {s: ev(aud_pink=s) for s in (0.3, 0.5)},
           "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20, "ckpt": ckpt, "alpha_const": alpha_const, "log": log}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("TEST", res["test_clean"], "sn", round(res["train_seconds"]), "probe sn", round(probe_time, 1))


if __name__ == "__main__":
    main()
