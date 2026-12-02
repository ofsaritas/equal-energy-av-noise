"""AV-MNIST üzerinde SIPN ve baseline'ları eğitir, sonucu result/ altına JSON olarak yazar.

Yöntemler:
  none      gürültüsüz geç füzyon
  gauss     sabit Gaussian özellik gürültüsü (sigma = --sigma0, rms ölçekli)
  moddrop   modality dropout (örnek başına p olasılıkla bir modalite sıfırlanır)
  ogmge     OGM-GE (Peng ve ark. CVPR 2022) -- 30 Kasım 2026'dan itibaren resmi main.py ile karşılaştırılarak düzeltildi (önceki sürüm: tanh(alpha*(oran-1)), tüm parametreler)
  tempo_fwd TEMPO'nun yalnızca ileri yön sönümlemesi (TAFFC 2026, Denk. 26-29);
            geri yön gürültüsü okunmadığı için uygulanmadı; q_base varsayımdır
  pini      öğrenilen özellik gürültüsü, K=1 bant, rho yok (PiNI tarzı)
  sipn      öğrenilen bant bazlı gürültü, K bant, rho koşullu
  sipn_norho  ablasyon: K bant, rho yok
  sipn_k1     ablasyon: K=1, rho var
ViT tarzı token füzyonu (models_attn.py, sıfırdan eğitilir):
  attn_none        gürültüsüz Transformer füzyonu
  attn_drop        dikkat ağırlıklarına dropout (DropAttention tarzı, p = --p_attn)
  attn_gauss       dikkat logitlerine sabit Gaussian gürültü (sigma = --sigma0)
  attn_moddrop     modality dropout (örnek başına bir modalitenin token'ları sıfırlanır)
  attn_pin         PIAN: öğrenilen, modalite gruplu, rho koşullu, rho önselli logit gürültüsü
  attn_pin_norho   ablasyon: rho girdisi yok, düz önsel
  attn_pin_shared  ablasyon: iki modaliteye ortak sigma, düz önsel
Girdi sinyaline gürültü (aynı Transformer füzyonu; amaç test anı bozulmaya dayanıklılık):
  attn_in_gauss    sabit girdi gürültüsü, sigma = --sigma0 * rms(girdi), iki modaliteye
  attn_in_rand     örnek başına sigma ~ U(0, --sigma_max) * rms(girdi) (standart gürültü artırması)
  attn_in_pin      öğrenilen girdi gürültüsü: SpectralNoise girdinin rfft2'sinde, K bant, modalite bazlı, rho yok
  attn_in_pin_k1   ablasyon: K=1
  attn_in_pin_eq   eşit bütçe: attn_in_rand ile aynı s ~ U(0, sigma_max) enerjisi; üreteç yalnızca bantlara dağıtımı öğrenir
  attn_in_adv_eq   min-max eşit bütçe: aynı bütçe, üreteç gradyan terslemeyle CE'yi en büyükler (bant dağıtımı, --adv_mix)
  attn_in_adv_xm   attn_in_adv_eq + modaliteler arası min-max bütçe (XModBudget)
Öğrenmesiz kontroller (aynı bütçe, aynı --adv_mix; üreteç yok):
  attn_in_fix_low  pi = (1-mix)*[1,0,..,0] + mix*n_k/N  (min-max'in dayandığı sınır noktası, sabit)
  attn_in_fix_xm   attn_in_fix_low + sabit modalite çarpanı --fix_beta "img,aud" (adv_xm'in eğitimde vardığı değer)
  attn_in_spec     pi = (1-mix)*P_k/sum P + mix*n_k/N, P_k örneğin bant gücü (sinyal varyansına göre, sabit SNR)
Test: Gaussian gürültü (eğitimle aynı tür) + görülmeyen bozulmalar: görüntü bulanıklığı, pembe (1/f) gürültü, modalite kaldırma.
Çıkarımda tüm gürültü/dropout kapalıdır.
"""
import argparse, copy, hashlib, json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import load_avmnist, load_cremad, cremad_inputs, batches
from models import FusionNet, SpectralNoise, BudgetSpectralNoise, XModBudget, C, radial_bands
from models_cremad import CremadNet, STEM_CH, D as CREMAD_D
from models_rsn import RandomSpectrumNoise
from models_attn import AttnNet, AttnNoise

MODS = ("img", "aud")
HERE = os.path.dirname(os.path.abspath(__file__))
PREP = lambda img, aud, train: (img, aud)  # AV-MNIST: girdi zaten hazır; CREMA-D'de main() değiştirir


def code_hash():
    h = hashlib.sha256()
    for f in ("data.py", "models.py", "models_cremad.py", "models_attn.py", "models_rsn.py", "train.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


def build(args):
    cremad = args.dataset in ("cremad", "ave", "vgg")  # AVE ve VGGSound-30, CREMA-D ile aynı ön işleme ve ağı kullanır
    n_cls = {"avmnist": 10, "cremad": 6, "ave": 28, "vgg": 30}[args.dataset]
    net = CremadNet(n_cls=n_cls, pretrained=args.pretrained) if cremad else FusionNet()
    m = args.method
    if m.startswith("attn"):
        dummy = ({"img": torch.zeros(1, 3, 224, 224), "aud": torch.zeros(1, 1, 257, 188)} if cremad
                 else {"img": torch.zeros(1, 1, 28, 28), "aud": torch.zeros(1, 1, 112, 112)})
        c_map = CREMAD_D if cremad else C
        net.eval()
        anet = AttnNet(net, c_map, n_cls, dummy, args.d_model, args.layers, args.heads)
        anet.train()
        if m in ("attn_in_pin_eq", "attn_in_adv_eq", "attn_in_adv_xm", "attn_in_fix_low", "attn_in_fix_xm", "attn_in_spec"):
            in_ch = {"img": 3 if cremad else 1, "aud": 1}
            adv = m != "attn_in_pin_eq"
            rule = {"attn_in_fix_low": "low", "attn_in_fix_xm": "low", "attn_in_spec": "spec"}.get(m)
            anet.in_noise = nn.ModuleDict({a: BudgetSpectralNoise(args.k, args.sigma_max, in_ch[a], dummy[a].shape[2:],
                                                                  adv=adv and rule is None, mix=args.adv_mix if adv else 0.0,
                                                                  rule=rule)
                                           for a in MODS})
            if m == "attn_in_adv_xm":
                anet.in_noise["xm"] = XModBudget(in_ch, args.adv_mix)
        elif m in ("attn_in_rsn", "attn_in_rwn"):  # öğrenmesiz, örnek başına rastgele spektral renk (eşit bütçe); bkz. models_rsn.py
            anet.in_noise = nn.ModuleDict({a: RandomSpectrumNoise(args.k, args.sigma_max, dummy[a].shape[2:],
                                                                  "fft" if m == "attn_in_rsn" else "haar", args.dir_alpha)
                                           for a in MODS})
        elif m.startswith("attn_in_pin"):
            in_ch = {"img": 3 if cremad else 1, "aud": 1}
            anet.in_noise = nn.ModuleDict({a: SpectralNoise(1 if m == "attn_in_pin_k1" else args.k, False, args.sigma_max,
                                                            args.sigma0, in_ch[a]) for a in MODS})
        if m.startswith("attn_pin"):
            anet.noise = AttnNoise(c_map, args.layers, args.heads, use_rho=(m == "attn_pin"),
                                   group_aware=(m != "attn_pin_shared"), gamma=args.prior_gamma if m == "attn_pin" else 0.0,
                                   sigma_max=args.sigma_max, sigma0=args.sigma0)
        return anet
    if m in ("pini", "sipn", "sipn_norho", "sipn_k1"):
        k = 1 if m in ("pini", "sipn_k1") else args.k
        use_rho = m in ("sipn", "sipn_k1")
        ch = STEM_CH if cremad else C
        net.noise = nn.ModuleDict({mm: SpectralNoise(k, use_rho, args.sigma_max, args.sigma0, ch) for mm in MODS})
    return net


def probe_scores(net, h, y, src="label", return_u=False):
    """Tek modlu sondalardan s_m (gradyansız, temiz özellik).
    src='label': doğru sınıf olasılığı; src='conf': en yüksek sınıf olasılığı (etiketsiz)."""
    with torch.no_grad():
        u = {m: net.head[m](h[m]) for m in MODS}
        p = {m: F.softmax(net.probe[m](u[m]), 1) for m in MODS}
        s = {m: (p[m].gather(1, y[:, None]).squeeze(1) if src == "label" else p[m].max(1).values) for m in MODS}
    return (s, u) if return_u else s


def forward_train(net, img, aud, y, args, diag=None):
    h = net.stems(img, aud)
    kl = torch.zeros((), device=y.device)
    m = args.method
    u_clean = None
    if net.noise is not None:
        s, u_clean = probe_scores(net, h, y, args.rho_src, return_u=True)
        if args.rho_mode == "batch":
            s = {a: s[a].mean().expand_as(s[a]) for a in MODS}
        for a, b in (("img", "aud"), ("aud", "img")):
            log_rho = torch.log((s[a] + 1e-6) / (s[b] + 1e-6)).clamp(-3, 3)
            h[a], kl_a = net.noise[a](h[a], log_rho)
            kl = kl + kl_a
            if diag is not None:
                d = diag.setdefault(a, {"log_rho": 0.0, "clamped": 0.0, "sigma": 0.0, "n": 0})
                d["log_rho"] += log_rho.mean().item()
                d["clamped"] += (log_rho.abs() >= 3).float().mean().item()
                d["sigma"] = d["sigma"] + net.noise[a].last_sigma.mean(0)
                d["n"] += 1
    elif m == "gauss":
        for a in MODS:
            rms = h[a].pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().detach()
            h[a] = h[a] + args.sigma0 * rms * torch.randn_like(h[a])
    u = {a: net.head[a](h[a]) for a in MODS}
    if m == "moddrop":
        drop = torch.rand(len(y), device=y.device) < args.p_drop
        which = torch.randint(0, 2, (len(y),), device=y.device)
        for i, a in enumerate(MODS):
            u[a] = u[a] * (~(drop & (which == i))).float()[:, None]
    elif m == "tempo_fwd":
        s = probe_scores(net, h, y)
        sb = {a: s[a].mean() for a in MODS}
        for a, b in (("img", "aud"), ("aud", "img")):
            rho = sb[a] / (sb[b] + 1e-6)
            q = min(1.0, args.q_base * (1 + args.tempo_lambda * math.tanh(rho.item() - 1))) if rho > 1 else 0.0
            if q > 0:
                mask = (torch.rand_like(u[a]) > q).float()
                u[a] = u[a] * mask / max(1e-6, 1 - q)
    logits = net.cls(torch.cat([u["img"], u["aud"]], 1))
    loss = F.cross_entropy(logits, y) + args.lam_kl * kl
    pu = u_clean if (args.probe_clean and u_clean is not None) else {a: u[a].detach() for a in MODS}
    loss = loss + sum(F.cross_entropy(net.probe[a](pu[a]), y) for a in MODS)
    return loss, logits, u, kl


def attn_log_rho(net, u):
    """Etiketsiz baskınlık: log(maks olasılık_img / maks olasılık_aud), gradyansız, [-3, 3]."""
    with torch.no_grad():
        s = {a: F.softmax(net.probe[a](u[a]), 1).max(1).values for a in MODS}
        return torch.log((s["img"] + 1e-6) / (s["aud"] + 1e-6)).clamp(-3, 3)


def input_noise(net, x, args, diag=None):
    """attn_in_* yöntemleri: eğitimde girdi sinyaline gürültü. Döner: (girdiler, KL)."""
    m, kl = args.method, torch.zeros((), device=x["img"].device)
    if args.in_drop > 0:  # girdi düzeyinde modalite kaldırma: test anındaki "modalite yok" ile aynı işlem (girdi sıfırlanır)
        b = len(x["img"])
        gone = torch.rand(b, device=x["img"].device) < args.in_drop
        which = torch.randint(0, 2, (b,), device=x["img"].device)
        for i, a in enumerate(MODS):
            x[a] = x[a] * (~(gone & (which == i))).float()[:, None, None, None]
    beta =net.in_noise["xm"](x) if net.in_noise is not None and "xm" in net.in_noise else None
    if m == "attn_in_fix_xm":
        fb = [float(v) for v in args.fix_beta.split(",")]
        beta = {a: torch.full((len(x[a]),), fb[i], device=x[a].device) for i, a in enumerate(MODS)}
    if beta is not None and diag is not None:
        d = diag.setdefault("in_beta", {"log_rho": 0.0, "clamped": 0.0, "sigma": 0.0, "n": 0})
        d["sigma"] = d["sigma"] + torch.stack([beta[a].detach().mean() for a in MODS])
        d["n"] += 1
    for a in MODS:
        rms = x[a].pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
        if m == "attn_in_gauss":
            x[a] = x[a] + args.sigma0 * rms * torch.randn_like(x[a])
        elif m == "attn_in_rand":
            s = args.sigma_max * torch.rand(len(x[a]), 1, 1, 1, device=x[a].device)
            x[a] = x[a] + s * rms * torch.randn_like(x[a])
        elif net.in_noise is not None:
            x[a], kl_a = (net.in_noise[a](x[a], torch.zeros(len(x[a]), device=x[a].device)) if beta is None
                          else net.in_noise[a](x[a], None, beta[a]))
            kl = kl + kl_a
            if diag is not None:
                d = diag.setdefault("in_" + a, {"log_rho": 0.0, "clamped": 0.0, "sigma": 0.0, "n": 0})
                d["sigma"] = d["sigma"] + net.in_noise[a].last_sigma.mean(0)
                d["n"] += 1
    return x, kl


def forward_train_attn(net, img, aud, y, args, diag=None):
    kl_in = torch.zeros((), device=y.device)
    if args.method.startswith("attn_in") or args.in_drop > 0:
        x, kl_in = input_noise(net, {"img": img, "aud": aud}, args, diag)
        img, aud = x["img"], x["aud"]
    mp = net.maps(img, aud)
    u = {a: mp[a].mean(dim=(2, 3)) for a in MODS}
    m = args.method
    kl, sigma = torch.zeros((), device=y.device), None
    if m == "attn_moddrop":
        drop = torch.rand(len(y), device=y.device) < args.p_drop
        which = torch.randint(0, 2, (len(y),), device=y.device)
        mp = {a: mp[a] * (~(drop & (which == i))).float()[:, None, None, None] for i, a in enumerate(MODS)}
    elif m == "attn_gauss":
        sigma = torch.full((len(y), args.layers, args.heads, 2), args.sigma0, device=y.device)
    elif net.noise is not None:
        log_rho = attn_log_rho(net, u)
        sigma, kl = net.noise(u, log_rho)
        if diag is not None:
            d = diag.setdefault("attn", {"log_rho": 0.0, "clamped": 0.0, "sigma": 0.0, "n": 0})
            d["log_rho"] += log_rho.mean().item()
            d["clamped"] += (log_rho.abs() >= 3).float().mean().item()
            d["sigma"] = d["sigma"] + net.noise.last_sigma.mean(0)
            d["n"] += 1
    logits = net.fusion(mp, sigma, args.p_attn if m == "attn_drop" else 0.0)
    if diag is not None:
        d = diag.setdefault("attn_mass", {"mass": 0.0, "n": 0})
        d["mass"] = d["mass"] + net.fusion.blocks[-1].last_attn_mass
        d["n"] += 1
    loss = F.cross_entropy(logits, y) + args.lam_kl * (kl + kl_in)
    loss = loss + sum(F.cross_entropy(net.probe[a](u[a].detach()), y) for a in MODS)
    return loss, logits, u, kl


def ogm_coeffs(net, u, y, alpha):
    """OGM-GE katsayıları (resmi main.py, 30 Kasım 2026 okundu): k = 1 - tanh(alpha * oran) baskın modalite için; oran = batch skorları toplamı oranı.
    Birleşik sınıflandırıcı modalite bloklarına ayrılır."""
    W, b = net.cls.weight, net.cls.bias
    with torch.no_grad():
        c = W.shape[1] // 2
        out = {"img": u["img"].float() @ W[:, :c].T + b / 2, "aud": u["aud"].float() @ W[:, c:].T + b / 2}
        sc = {a: F.softmax(out[a], 1).gather(1, y[:, None]).sum() for a in MODS}
        r = (sc["img"] / sc["aud"]).item()
    coef = {"img": 1.0, "aud": 1.0}
    if r > 1:
        coef["img"] = 1 - math.tanh(alpha * r)
    else:
        coef["aud"] = 1 - math.tanh(alpha * (1 / r))
    return coef


def gauss_blur(x, sigma_px):
    """Ayrılabilir Gaussian bulanıklaştırma, kanal başına, yansıtmalı kenar."""
    r = max(1, int(3 * sigma_px + 0.5))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma_px ** 2)); k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def pink_noise(shape, g, device):
    """2B 1/f (pembe) gürültü: beyaz gürültünün genliği radyal frekansla 1/f ölçeklenir; örnek başına birim std."""
    w = torch.randn(shape, device=device, generator=g)
    H, W = shape[-2:]
    fy = torch.fft.fftfreq(H, device=device).abs()
    fx = torch.fft.rfftfreq(W, device=device)
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).clamp(min=1.0 / max(H, W))
    x = torch.fft.irfft2(torch.fft.rfft2(w) / r, s=(H, W))
    x = x - x.mean(dim=(1, 2, 3), keepdim=True)
    return x / x.std(dim=(1, 2, 3), keepdim=True)


@torch.no_grad()
def band_noise(x, band, eps, k, g):
    """Bant duyarlılık testi: Gaussian gürültü yalnızca rfft2'nin `band` radyal bandına. Toplam enerji, std = eps * rms(x)
    beyaz gürültüyle aynı (katsayı başına std = eps * rms * sqrt(N / n_band)). Böylece bantlar eşit enerjide karşılaştırılır."""
    H, W = x.shape[-2:]
    bands = radial_bands(H, W, k, x.device)
    mask = (bands == band).float()
    scale = math.sqrt(bands.numel() / mask.sum().item())
    rms = x.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
    Hf = torch.fft.rfft2(x.float(), norm="ortho")
    e = torch.complex(torch.randn(Hf.shape, device=x.device, generator=g), torch.randn(Hf.shape, device=x.device, generator=g))
    return torch.fft.irfft2(Hf + eps * rms * scale * mask * e / math.sqrt(2), s=(H, W), norm="ortho")


@torch.no_grad()
def evaluate(net, split, bs=250, img_std=0.0, aud_std=0.0, drop=None, img_blur=0.0, img_pink=0.0, aud_pink=0.0, band=None):
    """img_blur: 28 piksel genişliğe göre Gaussian σ (piksel); gerçek σ = img_blur * W / 28.
    img_pink / aud_pink: mutlak std ile pembe gürültü. Bu üçü eğitimde görülmeyen bozulmalardır.
    band = (modalite, bant, eps): bant duyarlılık testi (band_noise)."""
    net.eval()
    correct = {"fused": 0, "img": 0, "aud": 0}
    n = 0
    g = torch.Generator(device=split[2].device).manual_seed(1234)  # sabit test gürültüsü
    for img, aud, y in batches(split, bs, shuffle=False):
        img, aud = PREP(img, aud, False)
        if img_std > 0:
            img = img + img_std * torch.randn(img.shape, device=img.device, generator=g)
        if aud_std > 0:
            aud = aud + aud_std * torch.randn(aud.shape, device=aud.device, generator=g)
        if img_blur > 0:
            img = gauss_blur(img, img_blur * img.shape[-1] / 28)
        if img_pink > 0:
            img = img + img_pink * pink_noise(img.shape, g, img.device)
        if aud_pink > 0:
            aud = aud + aud_pink * pink_noise(aud.shape, g, aud.device)
        if band is not None:
            if band[0] == "img":
                img = band_noise(img, band[1], band[2], 4, g)
            else:
                aud = band_noise(aud, band[1], band[2], 4, g)
        if drop == "img":
            img = torch.zeros_like(img)
        if drop == "aud":
            aud = torch.zeros_like(aud)
        if isinstance(net, AttnNet):
            mp = net.maps(img, aud)
            u = {a: mp[a].mean(dim=(2, 3)) for a in MODS}
            fused = net.fusion(mp)
        else:
            h = net.stems(img, aud)
            u = {a: net.head[a](h[a]) for a in MODS}
            fused = net.cls(torch.cat([u["img"], u["aud"]], 1))
        correct["fused"] += (fused.argmax(1) == y).sum().item()
        for a in MODS:
            correct[a] += (net.probe[a](u[a]).argmax(1) == y).sum().item()
        n += len(y)
    net.train()
    return {k: v / n for k, v in correct.items()}


@torch.no_grad()
def mean_sigma(net, split, bs=250, src="label"):
    """SIPN: test kümesinde öğrenilen bant sigma ortalaması (gürültü yalnızca ölçülür)."""
    if net.noise is None:
        return None
    net.eval()
    acc = {a: 0 for a in MODS}
    n = 0
    if isinstance(net, AttnNet):  # PIAN: modalite grubu başına ortalama sigma
        for img, aud, y in batches(split, bs, shuffle=False):
            img, aud = PREP(img, aud, False)
            mp = net.maps(img, aud)
            u = {a: mp[a].mean(dim=(2, 3)) for a in MODS}
            net.noise(u, attn_log_rho(net, u))
            acc["img"] = acc["img"] + net.noise.last_sigma[:, 0].sum()
            acc["aud"] = acc["aud"] + net.noise.last_sigma[:, 1].sum()
            n += len(y)
        net.train()
        return {a: [(acc[a] / n).item()] for a in MODS}
    for img, aud, y in batches(split, bs, shuffle=False):
        img, aud = PREP(img, aud, False)
        h = net.stems(img, aud)
        s = probe_scores(net, h, y, src)
        for a, b in (("img", "aud"), ("aud", "img")):
            log_rho = torch.log((s[a] + 1e-6) / (s[b] + 1e-6)).clamp(-3, 3)
            net.noise[a](h[a], log_rho)
            acc[a] = acc[a] + net.noise[a].last_sigma.sum(0)
        n += len(y)
    return {a: (acc[a] / n).tolist() for a in MODS}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--sigma_max", type=float, default=1.0)
    p.add_argument("--in_drop", type=float, default=0.0, help="attn_in_* ve attn_none: girdi düzeyinde tek modalite kaldırma olasılığı (örnek başına)")
    p.add_argument("--fix_beta", type=str, default="1.0,1.0", help="attn_in_fix_xm: sabit (img, aud) bütçe çarpanı, toplam 2")
    p.add_argument("--dir_alpha", type=float, default=1.0, help="attn_in_rsn/rwn: Dirichlet yoğunluğu (önceden sabit, ayarlanmadı)")
    p.add_argument("--adv_mix", type=float, default=0.5, help="attn_in_adv_*: bütçenin beyaz kalan payı (önceden sabit, ayarlanmadı)")
    p.add_argument("--sigma0", type=float, default=0.3)
    p.add_argument("--lam_kl", type=float, default=0.01)
    p.add_argument("--p_drop", type=float, default=0.25)
    p.add_argument("--ogm_alpha", type=float, default=0.5)
    p.add_argument("--q_base", type=float, default=0.2)
    p.add_argument("--tempo_lambda", type=float, default=1.0)
    # Teşhis bayrakları (varsayılanlar 1. turdaki davranışı korur)
    p.add_argument("--rho_src", choices=["label", "conf"], default="label")
    p.add_argument("--rho_mode", choices=["sample", "batch"], default="sample")
    p.add_argument("--probe_clean", type=int, default=0)
    # Veri seti ve optimizasyon (varsayılanlar AV-MNIST turlarını korur)
    p.add_argument("--dataset", choices=["avmnist", "cremad", "ave", "vgg"], default="avmnist")
    p.add_argument("--opt", choices=["adam", "sgd"], default="adam")
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--lr_step", type=int, default=0)  # >0: StepLR(adım, 0.1)
    p.add_argument("--pretrained", choices=["none", "img", "both"], default="none")  # yalnızca CREMA-D
    # ViT tarzı füzyon ve PIAN
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--p_attn", type=float, default=0.1)
    p.add_argument("--prior_gamma", type=float, default=1.0)
    args = p.parse_args()
    if os.environ.get("GPU_FRAC"):  # paralel koşularda PyTorch önbelleği tek sürecin belleği doldurmasın (30 Kasım 2026: CUDA OOM)
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_FRAC"]))

    global PREP
    torch.manual_seed(args.seed)
    dev = "cuda"
    if args.dataset in ("cremad", "ave", "vgg"):
        data = load_cremad(args.data, dev, store="cpu" if args.dataset == "vgg" else "gpu")
        PREP = cremad_inputs
    else:
        data = load_avmnist(args.data, dev)
    net = build(args).to(dev)
    if args.opt == "sgd":
        opt = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    else:
        opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, args.lr_step, 0.1) if args.lr_step > 0 else None
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    log, best, best_state = [], -1, None
    t0 = time.time()
    for ep in range(args.epochs):
        tot, nb, diag = 0.0, 0, {}
        for img, aud, y in batches(data["train"], args.bs, shuffle=True, generator=gen):
            img, aud = PREP(img, aud, True)
            fwd = forward_train_attn if args.method.startswith("attn") else forward_train
            loss, logits, u, kl = fwd(net, img, aud, y, args, diag)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.method == "ogmge":
                coef = ogm_coeffs(net, u, y, args.ogm_alpha)
                for a in MODS:
                    for prm in list(net.stem[a].parameters()) + list(net.head[a].parameters()):
                        if prm.grad is not None and prm.grad.dim() == 4:  # resmi kod: yalnızca 4B (evrişim) ağırlıkları
                            prm.grad = prm.grad * coef[a] + torch.randn_like(prm.grad) * (prm.grad.std() + 1e-8)
            opt.step()
            tot += loss.item(); nb += 1
        if sched is not None:
            sched.step()
        va = evaluate(net, data["valid"])
        dg = {a: ({"cls_attn_mass_cls_img_aud": (d["mass"] / d["n"]).mean(0).tolist()} if a == "attn_mass" else
                  {"log_rho": d["log_rho"] / d["n"], "clamped_frac": d["clamped"] / d["n"],
                   "sigma": (d["sigma"] / d["n"]).tolist()}) for a, d in diag.items()}
        log.append({"epoch": ep, "train_loss": tot / nb, "valid": va, "diag": dg})
        print(f"[{args.method} s{args.seed}] ep{ep} loss {tot/nb:.4f} valid {va}", flush=True)
        if va["fused"] > best:
            best, best_state = va["fused"], copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    res = {
        "method": args.method, "seed": args.seed, "args": vars(args), "code_sha256_16": code_hash(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "train_seconds": time.time() - t0, "best_valid_fused": best,
        "best_epoch": max(range(len(log)), key=lambda i: log[i]["valid"]["fused"]),
        "test_clean": evaluate(net, data["test"]),
        "test_aud_noise": {s: evaluate(net, data["test"], aud_std=s) for s in (0.1, 0.3, 0.5)},
        "test_img_noise": {s: evaluate(net, data["test"], img_std=s) for s in (0.1, 0.3, 0.5)},
        "test_drop_img": evaluate(net, data["test"], drop="img"),
        "test_drop_aud": evaluate(net, data["test"], drop="aud"),
        "test_img_blur": {s: evaluate(net, data["test"], img_blur=s) for s in (1.0, 2.0)},
        "test_img_pink": {s: evaluate(net, data["test"], img_pink=s) for s in (0.3, 0.5)},
        "test_aud_pink": {s: evaluate(net, data["test"], aud_pink=s) for s in (0.3, 0.5)},
        "test_band_noise": {str(e): {a: {str(b): evaluate(net, data["test"], band=(a, b, e)) for b in range(4)} for a in MODS}
                            for e in (0.5, 1.0)},
        "test_mean_sigma": mean_sigma(net, data["test"], src=args.rho_src),
        "log": log,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("TEST", res["test_clean"])


if __name__ == "__main__":
    main()
