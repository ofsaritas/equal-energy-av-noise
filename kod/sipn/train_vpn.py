"""Sadık π-noise (VPN, Zhang ve ark., arXiv 2306.07651) ve aynı enerjili rastgele gürültü kontrolleri (1 Aralık 2026).
Yazarların resmî koduyla (github.com/hyzhang98/VPN: pi_noise_generator.py, train.py; 1 Aralık 2026'da okundu) hizalıdır:
  - kayıp yalnızca gürültülü girdide çapraz entropi (makaledeki L_base terimi resmî kodda yok)
  - DNN3 üreteci: ağırlıklar N(0, 0.002), sapmalar 0; std = |çıktı|
  - etiket eklemesi: x + 0.01 * y / (C - 1)
  - test: her sınıf için gürültü, argmax_Y q(Y | x + eps_Y)
Ön kayıt, sapmalar ve değişiklik günlüğü: ../../ai_md/vpn_deneyi_onkayit.md
train.py DEĞİŞTİRİLMEZ; veri, ağ (attention füzyonu) ve bozulma testleri oradan alınır.
Yöntemler (--method):
  vpn       eps = N(0,I) * |DNN3(x + etiket)|            (enerji serbest)
  vpneq     aynı üreteç, rms(eps) = s*rms(x), s ~ U(0,1)  (eşit enerji)
  rand2     eps = s*rms(x)*N(0,I)                         (train.py'deki attn_in_rand ile aynı eğitim)
  vpnmatch  eps = std_m(epoch)*N(0,I); std_m = aynı tohumun vpn koşusunun epoch ortalaması (--match_from)
Çıktı JSON: test_* = test gürültüsü KAPALI; "on" = AÇIK (öğrenilen: sınıf başına; rastgele: tek çekim); "noise_only" = etiket sızıntısı tanısı.
"""
import argparse, copy, hashlib, json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

import train as T
from data import load_avmnist, load_cremad, cremad_inputs, batches

MODS = ("img", "aud")
LEARNED = ("vpn", "vpneq")
CONDS = [("test_clean", None, {})] + \
    [("test_aud_noise", s, {"aud_std": s}) for s in (0.1, 0.3, 0.5)] + \
    [("test_img_noise", s, {"img_std": s}) for s in (0.1, 0.3, 0.5)] + \
    [("test_drop_img", None, {"drop": "img"}), ("test_drop_aud", None, {"drop": "aud"})] + \
    [("test_img_blur", s, {"img_blur": s}) for s in (1.0, 2.0)] + \
    [("test_img_pink", s, {"img_pink": s}) for s in (0.3, 0.5)] + \
    [("test_aud_pink", s, {"aud_pink": s}) for s in (0.3, 0.5)]


class DNN3Gen(nn.Module):
    """f_theta: d-1024-1024-d; çıktının mutlak değeri diyagonal std (işaret, N(0,I) ile çarpıldığı için dağılımı değiştirmez)."""

    def __init__(self, shape):
        super().__init__()
        d = math.prod(shape)
        self.net = nn.Sequential(nn.Linear(d, 1024), nn.ReLU(inplace=True), nn.Linear(1024, 1024), nn.ReLU(inplace=True),
                                 nn.Linear(1024, d))
        for m in self.net:  # resmî başlatma
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.002)
                nn.init.zeros_(m.bias)

    def forward(self, x, y, n_cls):
        xh = x.flatten(1) + 0.01 * y.float()[:, None] / (n_cls - 1)
        return self.net(xh).abs().view_as(x)


def rms(t):
    return t.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()


def make_noise(method, gens, x, y, n_cls, args, std_ep=None, generator=None):
    """x: {mod: tensör}; döner {mod: eps}."""
    out = {}
    for a in MODS:
        v = x[a]
        z = torch.randn(v.shape, device=v.device, generator=generator)
        if method == "vpnmatch":
            out[a] = std_ep[a] * z
            continue
        if method in LEARNED:
            e = z * gens[a](v, y, n_cls)
            if method == "vpn":
                out[a] = e
                continue
        else:
            e = z
        s = args.sigma_max * torch.rand(len(v), 1, 1, 1, device=v.device, generator=generator)
        tgt = s * rms(v).detach()
        out[a] = e * (tgt / rms(e).clamp_min(1e-12)) if method == "vpneq" else tgt * e
    return out


def logits_of(net, img, aud):
    mp = net.maps(img, aud)
    return net.fusion(mp), mp


def corrupt(img, aud, g, img_std=0.0, aud_std=0.0, drop=None, img_blur=0.0, img_pink=0.0, aud_pink=0.0):
    """train.evaluate içindeki bozulmaların aynısı, aynı sırayla (aynı üreteçle aynı gürültü)."""
    if img_std > 0:
        img = img + img_std * torch.randn(img.shape, device=img.device, generator=g)
    if aud_std > 0:
        aud = aud + aud_std * torch.randn(aud.shape, device=aud.device, generator=g)
    if img_blur > 0:
        img = T.gauss_blur(img, img_blur * img.shape[-1] / 28)
    if img_pink > 0:
        img = img + img_pink * T.pink_noise(img.shape, g, img.device)
    if aud_pink > 0:
        aud = aud + aud_pink * T.pink_noise(aud.shape, g, aud.device)
    if drop == "img":
        img = torch.zeros_like(img)
    if drop == "aud":
        aud = torch.zeros_like(aud)
    return img, aud


@torch.no_grad()
def evaluate_on(net, gens, split, n_cls, args, std_last, bs=250, **kw):
    """Test gürültüsü AÇIK. Öğrenilen: Algoritma 2 (etiket bilinmez, her Y denenir)."""
    net.eval()
    dev = split[2].device
    g = torch.Generator(device=dev).manual_seed(1234)  # bozulma: train.evaluate ile aynı
    gn = torch.Generator(device=dev).manual_seed(4321)  # çıkarım gürültüsü
    correct, n = 0, 0
    for img, aud, y in batches(split, bs, shuffle=False):
        img, aud = T.PREP(img, aud, False)
        img, aud = corrupt(img, aud, g, **kw)
        x = {"img": img, "aud": aud}
        if args.method in LEARNED:
            score = torch.empty(len(y), n_cls, device=dev)
            for c in range(n_cls):
                yc = torch.full_like(y, c)
                e = make_noise(args.method, gens, x, yc, n_cls, args, generator=gn)
                lg, _ = logits_of(net, img + e["img"], aud + e["aud"])
                score[:, c] = F.log_softmax(lg.float(), 1)[:, c]
            pred = score.argmax(1)
        else:
            e = make_noise(args.method, gens, x, y, n_cls, args, std_ep=std_last, generator=gn)
            pred = logits_of(net, img + e["img"], aud + e["aud"])[0].argmax(1)
        correct += (pred == y).sum().item()
        n += len(y)
    net.train()
    return {"fused": correct / n}


@torch.no_grad()
def noise_only(net, gens, split, n_cls, args, bs=250):
    """Sınıflandırıcı yalnızca eps görür (x = 0). Doğru koşul y ve rastgele yanlış koşul y'."""
    net.eval()
    dev = split[2].device
    g = torch.Generator(device=dev).manual_seed(99)
    acc_t = acc_w = agree_w = n = 0
    for img, aud, y in batches(split, bs, shuffle=False):
        img, aud = T.PREP(img, aud, False)
        x = {"img": img, "aud": aud}
        wrong = (y + 1 + torch.randint(0, n_cls - 1, y.shape, device=dev, generator=g)) % n_cls
        for cond, tag in ((y, "t"), (wrong, "w")):
            e = make_noise(args.method, gens, x, cond, n_cls, args, generator=g)
            pred = logits_of(net, e["img"], e["aud"])[0].argmax(1)
            if tag == "t":
                acc_t += (pred == y).sum().item()
            else:
                acc_w += (pred == y).sum().item()
                agree_w += (pred == wrong).sum().item()
        n += len(y)
    net.train()
    return {"acc_cond_true": acc_t / n, "acc_cond_wrong": acc_w / n, "pred_equals_wrong_cond": agree_w / n, "chance": 1 / n_cls}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--method", required=True, choices=["vpn", "vpneq", "rand2", "vpnmatch"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", choices=["avmnist", "cremad", "ave"], default="avmnist")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--opt", choices=["adam", "sgd"], default="adam")
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--lr_step", type=int, default=0)
    p.add_argument("--pretrained", choices=["none", "img", "both"], default="none")
    p.add_argument("--sigma_max", type=float, default=1.0)
    p.add_argument("--gen_lr", type=float, default=1e-3)
    p.add_argument("--match_from", default="")
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    args = p.parse_args()
    if os.environ.get("GPU_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_FRAC"]))

    torch.manual_seed(args.seed)
    dev = "cuda"
    if args.dataset == "avmnist":
        data = load_avmnist(args.data, dev)
        shapes = {"img": (1, 28, 28), "aud": (1, 112, 112)}
    else:
        data = load_cremad(args.data, dev)
        T.PREP = cremad_inputs
        shapes = {"img": (3, 224, 224), "aud": (1, 257, 188)}
    n_cls = {"avmnist": 10, "cremad": 6, "ave": 28}[args.dataset]

    bargs = argparse.Namespace(**vars(args))
    bargs.method = "attn_in_rand"  # üretecsiz, düz attention-füzyon ağı
    net = T.build(bargs).to(dev)
    gens = nn.ModuleDict({a: DNN3Gen(shapes[a]) for a in MODS}).to(dev) if args.method in LEARNED else None
    params = list(net.parameters())
    # üreteç her veri setinde Adam, lr --gen_lr (ön kayıt, Değişiklik 2)
    gopt = torch.optim.Adam(gens.parameters(), lr=args.gen_lr) if gens is not None else None
    if args.opt == "sgd":
        opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.wd)
    else:
        opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, args.lr_step, 0.1) if args.lr_step > 0 else None
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    match = None
    if args.method == "vpnmatch":
        src = json.load(open(args.match_from))
        assert src["method"] == "vpn" and src["seed"] == args.seed and src["args"]["dataset"] == args.dataset
        match = [ep["noise_rms"] for ep in src["log"]]
        assert len(match) >= args.epochs

    log, best, best_state, best_ep = [], -1, None, 0
    t0 = time.time()
    for ep in range(args.epochs):
        tot, nb = 0.0, 0
        acc = {k: torch.zeros((), device=dev) for k in ("nimg", "naud", "ximg", "xaud")}
        std_ep = match[ep] if match else None
        for img, aud, y in batches(data["train"], args.bs, shuffle=True, generator=gen):
            img, aud = T.PREP(img, aud, True)
            e = make_noise(args.method, gens, {"img": img, "aud": aud}, y, n_cls, args, std_ep=std_ep)
            lg, mp = logits_of(net, img + e["img"], aud + e["aud"])
            loss = F.cross_entropy(lg, y)
            loss = loss + sum(F.cross_entropy(net.probe[a](mp[a].mean(dim=(2, 3)).detach()), y) for a in MODS)
            opt.zero_grad(set_to_none=True)
            if gopt is not None:
                gopt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if gopt is not None:
                gopt.step()
            with torch.no_grad():
                for a, v in (("img", img), ("aud", aud)):
                    acc["n" + a] += rms(e[a].float()).mean()
                    acc["x" + a] += rms(v.float()).mean()
            tot += loss.item(); nb += 1
        if sched is not None:
            sched.step()
        va = T.evaluate(net, data["valid"])
        m = {k: v.item() / nb for k, v in acc.items()}
        rec = {"epoch": ep, "train_loss": tot / nb, "valid": va,
               "noise_rms": {a: m["n" + a] for a in MODS}, "x_rms": {a: m["x" + a] for a in MODS}}
        log.append(rec)
        print(f"[{args.method} s{args.seed}] ep{ep} loss {tot/nb:.4f} noise/x img {m['nimg']/m['ximg']:.4f} aud {m['naud']/m['xaud']:.4f} "
              f"valid {va['fused']:.4f}", flush=True)
        if va["fused"] > best:
            best, best_ep = va["fused"], ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if gens is not None:
                best_gen = {k: v.detach().cpu().clone() for k, v in gens.state_dict().items()}

    net.load_state_dict(best_state)
    if gens is not None:
        gens.load_state_dict(best_gen)
        gens.eval()
    h = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
    res = {"method": args.method, "seed": args.seed, "args": vars(args), "code_sha256_16": h, "train_py_hash": T.code_hash(),
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "train_seconds": time.time() - t0,
           "best_valid_fused": best, "best_epoch": best_ep, "on": {}, "log": log}
    std_last = log[best_ep]["noise_rms"] if args.method == "vpnmatch" else None
    if args.method == "vpnmatch":
        std_last = match[best_ep]
    for key, sub, kw in CONDS:
        off = T.evaluate(net, data["test"], **kw)
        on = evaluate_on(net, gens, data["test"], n_cls, args, std_last, **kw)
        if sub is None:
            res[key], res["on"][key] = off, on
        else:
            res.setdefault(key, {})[str(sub)] = off
            res["on"].setdefault(key, {})[str(sub)] = on
    res["test_band_noise"] = {str(e): {a: {str(b): T.evaluate(net, data["test"], band=(a, b, e)) for b in range(4)} for a in MODS}
                              for e in (0.5, 1.0)}
    res["noise_only"] = noise_only(net, gens, data["test"], n_cls, args, ) if args.method != "vpnmatch" else None
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("TEST off", res["test_clean"]["fused"], "on", res["on"]["test_clean"]["fused"], "noise_only", res["noise_only"])


if __name__ == "__main__":
    main()
