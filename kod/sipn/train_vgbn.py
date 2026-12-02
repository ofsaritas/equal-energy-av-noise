"""VGBN (Validation-Guided Beneficial Noise) — AV-MNIST, global (örnekten bağımsız) bant/modalite logitleri, bilevel (tek adım açılımlı) meta-gradyan.
PROTOCOL_LOCK.md (2 Aralık 2026 kaydı) ile yazıldı; train.py/train_v2.py'ye dokunmaz, onların veri/ağ/değerlendirme kodunu ve kesin enerji uygulamasını yeniden kullanır.

Veri bölme (grup güvenli): AV-MNIST train (55 000) ses klibine göre gruplanır (aynı ses spektrogramı = aynı grup; 1 601 klip). Klip gruplarının %10'u (sabit tohum 12345,
tüm koşularda aynı) META-DOĞRULAMA kümesi; kalan = INNER-TRAIN. Model seçimi (en iyi epoch) için eski valid (son 5 000, train ile klip paylaşır) aynen kullanılır; test hiçbir ayarda kullanılmaz.
Yöntemler (hepsi inner-train üzerinde eğitilir, böylece eğitim örneği sayısı eşit):
  vgbn        phi (band logitleri, modalite başına 4) ve psi (modalite logiti) meta-gradyanla güncellenir; L_outer = L_meta_clean(theta') + lambda_val * L_meta_corrupt(theta')
  vgbn_clean  yalnız L_meta_clean ; vgbn_corr yalnız L_meta_corrupt        [kontroller]
  vgbn_rphi   phi/psi aynı sıklık ve aynı gradyan normuyla ama RASTGELE yönde güncellenir [kontrol: ek hesaplama/rastgele yürüyüş]
  vg_rand     pi_white, beta=1 ; vg_rsn Dirichlet(1) ; vg_saeen SAEEN-static (alpha 0.5) — inner-train üzerinde  [kontroller]
Parametrizasyon: pi_m = (1-a) pi_white + a softmax(phi_m) (a=0.5; phi başlangıcı log pi_white -> başlangıç tam beyaz); beta_m = 2((1-g)/2 + g q_m), q = softmax(psi) (psi=0 -> beta=1), g=0.5.
Tüm gürültü kesin RMS (exact_noise); enerji oranı her 10 batch'te denetlenir (ihlalde koşu durur).
Meta-bozulma (meta-corrupt) ailesi: her iki modaliteye beyaz Gauss gürültü std 0.4 (testteki 0.1/0.3/0.5 ile örtüşen bir AİLE: test Gauss koşulları bu yüzden 'görülmeyen' diye sunulmaz; blur/pembe/çıkarma 'görülmeyen' kalır).
Meta adımı: her --meta_every eğitim adımında (warm-up %10 sonrası) theta' = theta - eta_meta * grad_theta L_inner(theta, phi) (create_graph=True, tam ikinci derece terimler korunur), L_outer'ın phi,psi'ye gradyanı; Adam(lr 0.05).
"""
import argparse, copy, hashlib, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "audit"))
import train as T  # noqa: E402
import train_v2 as V  # noqa: E402  (band_sensitivity, p_from_S, K)
from data import load_avmnist, batches  # noqa: E402
from exact_energy import exact_noise, white_pi  # noqa: E402

MODS = T.MODS
K = V.K
METHODS = ("vgbn", "vgbn_clean", "vgbn_corr", "vgbn_rphi", "vg_rand", "vg_rsn", "vg_saeen")
META = ("vgbn", "vgbn_clean", "vgbn_corr", "vgbn_rphi")


def code_hash():
    h = hashlib.sha256()
    for f in ("data.py", "models.py", "models_attn.py", "train.py", "train_v2.py", "train_vgbn.py", "../audit/exact_energy.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


class TrainWrap(nn.Module):
    def __init__(self, net, fargs):
        super().__init__(); self.net, self.fargs = net, fargs

    def forward(self, img, aud, y):
        return T.forward_train_attn(self.net, img, aud, y, self.fargs, None)[0]


class EvalWrap(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, i, a):
        return self.net.fusion(self.net.maps(i, a))


def pi_beta(phi, psi, white, alpha, gamma):
    """phi: {m: (K,)}, psi: (2,) -> pi {m: (K,)}, beta {m: scalar}"""
    pi = {m: (1 - alpha) * white[m] + alpha * torch.softmax(phi[m], 0) for m in MODS}
    q = torch.softmax(psi, 0)
    bm = 2 * ((1 - gamma) / 2 + gamma * q)
    return pi, {m: bm[i] for i, m in enumerate(MODS)}


def noisy(x, pi_m, beta_m, s, gen):
    b = x.shape[0]
    bt = beta_m.expand(b) if beta_m is not None else None
    return x + exact_noise(x, pi_m[None].expand(b, K), s, K, beta=bt, gen=gen)


def audio_groups(aud):
    a = torch.cat([(aud[i:i + 2000].reshape(min(2000, len(aud) - i), -1) * 255).round().to(torch.uint8).cpu() for i in range(0, len(aud), 2000)]).numpy()
    ids = {}
    out = np.empty(len(a), dtype=np.int64)
    for i in range(len(a)):
        out[i] = ids.setdefault(hashlib.md5(a[i].tobytes()).hexdigest(), len(ids))
    return out, len(ids)


def outer_loss(wrap_tr, wrap_ev, params, buffers, phi, psi, white, args, batch, meta, gen, lam_clean, lam_corr, eta):
    """L_outer(phi,psi) = lam_clean * L_meta_clean(theta') + lam_corr * L_meta_corrupt(theta'); theta' = theta - eta * grad L_inner(theta, phi)."""
    img, aud, y = batch
    b = len(y)
    pi, beta = pi_beta(phi, psi, white, args.alpha, args.gamma)
    x = {"img": img, "aud": aud}
    for m in MODS:
        s = args.sigma_max * torch.rand(b, device=img.device, generator=gen)
        x[m] = noisy(x[m], pi[m], beta[m], s, gen)
    bufs = {k: v.clone() for k, v in buffers.items()}  # BN istatistiklerinin gerçek ağda değişmemesi için kopya
    wrap_tr.train()
    loss_in = functional_call(wrap_tr, ({"net." + k: v for k, v in params.items()}, {"net." + k: v for k, v in bufs.items()}), (x["img"], x["aud"], y))
    grads = torch.autograd.grad(loss_in, list(params.values()), create_graph=True)
    p2 = {"net." + k: p - eta * g for (k, p), g in zip(params.items(), grads)}
    mi, ma, my = meta
    wrap_ev.eval()
    b2 = {"net." + k: v for k, v in buffers.items()}
    def ev(i, a):
        return functional_call(wrap_ev, (p2, b2), (i, a))
    out = 0.0
    parts = {}
    if lam_clean:
        lc = F.cross_entropy(ev(mi, ma), my); out = out + lam_clean * lc; parts["clean"] = lc.item()
    if lam_corr:
        ni = mi + 0.4 * torch.randn(mi.shape, device=mi.device, generator=gen)
        na = ma + 0.4 * torch.randn(ma.shape, device=ma.device, generator=gen)
        lk = F.cross_entropy(ev(ni, na), my); out = out + lam_corr * lk; parts["corrupt"] = lk.item()
    return out, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/avmnist_indirme/avmnist")
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sigma_max", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--warm_frac", type=float, default=0.1)
    ap.add_argument("--meta_every", type=int, default=10)
    ap.add_argument("--eta_meta", type=float, default=0.01)
    ap.add_argument("--lr_phi", type=float, default=0.05)
    ap.add_argument("--lam_val", type=float, default=1.0)
    ap.add_argument("--meta_frac", type=float, default=0.1)
    ap.add_argument("--meta_bs", type=int, default=128)
    ap.add_argument("--calib_n", type=int, default=2048)
    ap.add_argument("--selftest", type=int, default=0)
    ap.add_argument("--save_ckpt", type=int, default=1)
    ap.add_argument("--d_model", type=int, default=128); ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4); ap.add_argument("--pretrained", default="none"); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--dataset", default="avmnist"); ap.add_argument("--dyn_every", type=int, default=5); ap.add_argument("--ema", type=float, default=0.9)
    args = ap.parse_args()
    if os.environ.get("GPU_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_FRAC"]))
    dev = "cuda"
    torch.manual_seed(args.seed)
    data = load_avmnist(args.data, dev)
    tr_i, tr_a, tr_y = data["train"]
    gid, ng_ = audio_groups(tr_a)
    rs = np.random.default_rng(12345)
    meta_groups = set(rs.choice(ng_, size=max(1, round(args.meta_frac * ng_)), replace=False).tolist())
    is_meta = np.array([g in meta_groups for g in gid])
    inner_idx = torch.from_numpy(np.where(~is_meta)[0]).to(dev); meta_idx = torch.from_numpy(np.where(is_meta)[0]).to(dev)
    inner = (tr_i[inner_idx], tr_a[inner_idx], tr_y[inner_idx]); meta = (tr_i[meta_idx], tr_a[meta_idx], tr_y[meta_idx])
    bargs = argparse.Namespace(**{**vars(args), "method": "attn_none"})
    net = T.build(bargs).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    order = torch.Generator(device=dev).manual_seed(args.seed)
    ng = torch.Generator(device=dev).manual_seed(args.seed + 10_000)
    mg = torch.Generator(device=dev).manual_seed(args.seed + 40_000)
    cg = torch.Generator(device="cpu").manual_seed(args.seed + 20_000)
    white = {"img": white_pi(28, 28, K).to(dev), "aud": white_pi(112, 112, K).to(dev)}
    phi = {m: torch.log(white[m]).clone().requires_grad_(True) for m in MODS}
    psi = torch.zeros(2, device=dev, requires_grad=True)
    opt_phi = torch.optim.Adam(list(phi.values()) + [psi], lr=args.lr_phi)
    fargs = argparse.Namespace(**{**vars(args), "method": "attn_none", "in_drop": 0.0, "lam_kl": 0.0, "p_attn": 0.1, "rho_src": "conf"})
    wtr, wev = TrainWrap(net, fargs), EvalWrap(net)
    warm = max(1, round(args.warm_frac * args.epochs))
    m = args.method
    lam_clean, lam_corr = (1.0, args.lam_val) if m in ("vgbn", "vgbn_rphi") else ((1.0, 0.0) if m == "vgbn_clean" else (0.0, 1.0))

    if args.selftest:  # meta-gradyanın phi'ye ulaştığı ve sonlu fark ile uyumu
        net.double(); net.train()  # sonlu fark için çift duyarlık (float32'de fark gürültü düzeyinde kalır)
        white = {k: v.double() for k, v in white.items()}
        phi = {k: v.detach().double().requires_grad_(True) for k, v in phi.items()}; psi = psi.detach().double().requires_grad_(True)
        params = {k: v for k, v in net.named_parameters()}; buffers = {k: v for k, v in net.named_buffers()}
        bi, ba, by = inner[0][:24].double(), inner[1][:24].double(), inner[2][:24]; mb = (meta[0][:48].double(), meta[1][:48].double(), meta[2][:48])
        def L(ph, ps, seed=5):
            torch.manual_seed(seed)  # dropout maskeleri her çağrıda aynı olsun (sonlu fark için)
            g = torch.Generator(device=dev).manual_seed(seed)
            return outer_loss(wtr, wev, params, buffers, ph, ps, white, args, (bi, ba, by), mb, g, lam_clean, lam_corr, args.eta_meta)[0]
        l0 = L(phi, psi); gphi = torch.autograd.grad(l0, list(phi.values()) + [psi])
        print("tekrar farkı |L(phi)-L(phi)| =", abs(L(phi, psi).item() - l0.item()))
        print("L_outer", l0.item(), "grad norms", [round(g.norm().item(), 6) for g in gphi])
        for eps in (1e-3, 1e-4, 1e-5):
            for (name, t, gi) in (("phi_img[0]", phi["img"], gphi[0]), ("phi_aud[1]", phi["aud"], gphi[1]), ("psi[0]", psi, gphi[2])):
                idx = 0 if name != "phi_aud[1]" else 1
                with torch.no_grad():
                    t[idx] += eps
                lp = L(phi, psi).item()
                with torch.no_grad():
                    t[idx] -= 2 * eps
                lm = L(phi, psi).item()
                with torch.no_grad():
                    t[idx] += eps
                fd = (lp - lm) / (2 * eps)
                print(f"eps {eps:g} {name}: autograd {gi[idx].item():.6e}  sonlu fark {fd:.6e}  bagil hata {abs(gi[idx].item() - fd) / (abs(fd) + 1e-12):.3e}")
        return

    calib = None
    if m == "vg_saeen":
        ci = torch.randperm(len(inner[2]), generator=cg)[:args.calib_n].to(dev)
        calib = (inner[0][ci], inner[1][ci], inner[2][ci])
    pi_cur = {a: white[a].clone() for a in MODS}
    beta_cur = {a: torch.ones((), device=dev) for a in MODS}
    log, best, best_state, t0 = [], -1, None, time.time()
    meta_time, n_meta, step = 0.0, 0, 0
    for ep in range(args.epochs):
        info = {}
        if m == "vg_saeen" and ep == warm:
            S, SE = V.band_sensitivity(net, calib, lambda i, a, t: (i, a), seed=args.seed + 30_000 + ep)
            for a in MODS:
                pi_cur[a] = V.p_from_S(S[a].to(dev), white[a], args.alpha)[0]
            info["S"] = {a: S[a].tolist() for a in MODS}
        tot, nb, er, mparts = 0.0, 0, {a: [] for a in MODS}, []
        for img, aud, y in batches(inner, args.bs, shuffle=True, generator=order):
            step += 1
            x = {"img": img, "aud": aud}
            if m in META and ep >= warm and step % args.meta_every == 0:
                t1 = time.time()
                params = {k: v for k, v in net.named_parameters()}; buffers = {k: v for k, v in net.named_buffers()}
                mi = torch.randint(0, len(meta[2]), (args.meta_bs,), device=dev, generator=mg)
                mb = (meta[0][mi], meta[1][mi], meta[2][mi])
                lo, parts = outer_loss(wtr, wev, params, buffers, phi, psi, white, args, (img, aud, y), mb, ng, lam_clean, lam_corr, args.eta_meta)
                gr = torch.autograd.grad(lo, list(phi.values()) + [psi], allow_unused=True)
                gr = [torch.zeros_like(p) if g is None else g for p, g in zip(list(phi.values()) + [psi], gr)]
                if m == "vgbn_rphi":
                    nrm = math.sqrt(sum(float(g.pow(2).sum()) for g in gr))
                    rnd = [torch.randn(g.shape, device=dev, generator=mg) for g in gr]
                    rn = math.sqrt(sum(float(r.pow(2).sum()) for r in rnd))
                    gr = [r * (nrm / max(rn, 1e-12)) for r in rnd]
                for p_, g_ in zip(list(phi.values()) + [psi], gr):
                    p_.grad = g_
                opt_phi.step(); opt_phi.zero_grad(set_to_none=True)
                net.zero_grad(set_to_none=True)
                parts["gnorm"] = math.sqrt(sum(float(g.pow(2).sum()) for g in gr)); mparts.append(parts)
                meta_time += time.time() - t1; n_meta += 1
                with torch.no_grad():
                    pi_t, beta_t = pi_beta(phi, psi, white, args.alpha, args.gamma)
                    pi_cur = {a: pi_t[a].detach() for a in MODS}; beta_cur = {a: beta_t[a].detach() for a in MODS}
            net.train()
            for a in MODS:
                b = len(y)
                s = args.sigma_max * torch.rand(b, device=dev, generator=ng)
                if m == "vg_rsn":
                    e = -torch.log(torch.rand(b, K, device=dev, generator=ng).clamp_min(1e-12)); pi = e / e.sum(1, keepdim=True)
                else:
                    pi = (white[a] if (m == "vg_rand" or ep < warm) else pi_cur[a])[None].expand(b, K)
                bt = beta_cur[a].expand(b) if (m in META and ep >= warm) else None
                with torch.no_grad():
                    d = exact_noise(x[a], pi, s, K, beta=bt, gen=ng)
                if nb % 10 == 0:
                    tgt = s * x[a].pow(2).mean(dim=(1, 2, 3)).sqrt() * (bt.sqrt() if bt is not None else 1.0)
                    okm = tgt > 1e-8  # s = 0 örneklerinde delta = 0 (protokol)
                    rr = (d.pow(2).mean(dim=(1, 2, 3)).sqrt() / tgt.clamp_min(1e-12))[okm].mean().item() if bool(okm.any()) else 1.0
                    if not (abs(rr - 1.0) < 1e-3):
                        raise RuntimeError(f"ENERJI_ORANI_IHLALI mod={a} ep={ep} nb={nb} oran={rr}")
                    er[a].append(rr)
                x[a] = x[a] + d
            loss, logits, u, kl = T.forward_train_attn(net, x["img"], x["aud"], y, fargs, None)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        va = T.evaluate(net, data["valid"])
        info.update({"epoch": ep, "train_loss": tot / nb, "valid": va, "pi": {a: pi_cur[a].tolist() for a in MODS}, "beta": {a: float(beta_cur[a]) for a in MODS},
                     "energy_ratio_mean": {a: sum(er[a]) / max(1, len(er[a])) for a in MODS},
                     "meta": ({k: float(np.mean([p[k] for p in mparts if k in p])) for k in ("clean", "corrupt", "gnorm") if any(k in p for p in mparts)} if mparts else None)})
        log.append(info)
        print(f"[{m} s{args.seed}] ep{ep} loss {tot/nb:.4f} valid {va['fused']:.4f} pi_img {[round(v, 3) for v in pi_cur['img'].tolist()]} beta {[round(float(beta_cur[a]), 3) for a in MODS]} E-ratio {info['energy_ratio_mean']['img']:.5f}", flush=True)
        if va["fused"] > best:
            best, best_state = va["fused"], copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    ckpt = None
    if args.save_ckpt:
        ckpt = os.path.join(os.path.dirname(args.out) or ".", "ckpt", os.path.basename(args.out).replace(".json", ".pt"))
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in best_state.items()}, ckpt)
    ev = lambda **kw: T.evaluate(net, data["test"], **kw)
    res = {"method": m, "seed": args.seed, "status": "PILOT" if 100 <= args.seed < 200 else ("CONFIRMATORY" if args.seed >= 200 else "OTHER"),
           "args": vars(args), "code_sha256_16": code_hash(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
           "n_inner": len(inner[2]), "n_meta": len(meta[2]), "meta_groups": len(meta_groups), "train_seconds": time.time() - t0, "meta_seconds": meta_time, "n_meta_steps": n_meta,
           "best_valid_fused": best, "best_epoch": max(range(len(log)), key=lambda i: log[i]["valid"]["fused"]),
           "test_clean": ev(),
           "test_aud_noise": {s: ev(aud_std=s) for s in (0.1, 0.3, 0.5)}, "test_img_noise": {s: ev(img_std=s) for s in (0.1, 0.3, 0.5)},
           "test_drop_img": ev(drop="img"), "test_drop_aud": ev(drop="aud"),
           "test_img_blur": {s: ev(img_blur=s) for s in (1.0, 2.0)}, "test_img_pink": {s: ev(img_pink=s) for s in (0.3, 0.5)},
           "test_aud_pink": {s: ev(aud_pink=s) for s in (0.3, 0.5)},
           "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20, "ckpt": ckpt, "log": log}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("TEST", res["test_clean"], "sn", round(res["train_seconds"]), "meta sn", round(meta_time, 1), "meta adım", n_meta)


if __name__ == "__main__":
    main()
