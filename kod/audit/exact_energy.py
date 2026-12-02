"""Kesin gerçek-uzay RMS'li, bant payı kontrollü spektral gürültü (yeni, 'exact' protokol; eski kod değişmedi).

Tanım: delta = target_rms * sum_k sqrt(pi_k) * u_k,  u_k = gerçek beyaz gürültünün k. radyal bantla süzülmüş ve
örnek-başı gerçek-uzay rms'i 1'e normalize edilmiş hâli. Bantların DFT desteği ayrık olduğundan u_k'lar Parseval gereği tam dik;
sum_k pi_k = 1 ise rms(delta) = target_rms (kayan nokta hassasiyetinde). target_rms = s * rms(x) [* sqrt(beta_m)].
Davranışlar: s=0 -> delta=0; pi_k=0 -> o bant sıfır; rms(x)=0 -> delta=0; boş bant (ör. küçük girdi) -> pi o banttan çıkarılıp yeniden normalize.
pi (b,K) ve s (b,) türevlenebilir; u_k'nın rastgeleliği yeniden parametrelenmiş (sabit) gürültüdür.
"""
import math
import torch


def radial_bands(h, w, k, device="cpu"):
    fy = torch.fft.fftfreq(h, device=device).abs()
    fx = torch.fft.rfftfreq(w, device=device)
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / math.sqrt(0.5)
    return torch.clamp((r * k).long(), max=k - 1)


def herm_weights(w, wf, device="cpu"):
    """rfft2 son ekseni için Parseval ağırlıkları: kendi eşleniği olan sütunlar (0 ve çift w'de Nyquist) 1, diğerleri 2."""
    wt = torch.full((wf,), 2.0, device=device)
    wt[0] = 1.0
    if w % 2 == 0:
        wt[-1] = 1.0
    return wt


def band_noise_unit(shape, bands, k, gen=None, device="cpu", dtype=torch.float32):
    """(b,c,h,w) için K adet birim-rms bant gürültüsü, (K,b,c,h,w). Boş bant için sıfır döner (ve 'valid' maskesi)."""
    b, c, h, w = shape
    z = torch.randn(shape, device=device, dtype=dtype, generator=gen)
    Z = torch.fft.rfft2(z, norm="ortho")
    outs, valid = [], []
    for j in range(k):
        m = (bands == j)
        valid.append(bool(m.any()))
        u = torch.fft.irfft2(Z * m.to(Z.dtype)[None, None], s=(h, w), norm="ortho")
        r = u.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
        outs.append(torch.where(r > 1e-12, u / r.clamp_min(1e-12), torch.zeros_like(u)))
    return torch.stack(outs), torch.tensor(valid, device=device)


def exact_noise(x, pi, s, k=4, beta=None, gen=None, eps=1e-12):
    """x: (b,c,h,w); pi: (b,K) bant payları (toplam 1); s: (b,) ; beta: (b,) modalite bütçe çarpanı (varsayılan 1)."""
    b, c, h, w = x.shape
    bands = radial_bands(h, w, k, x.device)
    u, valid = band_noise_unit(x.shape, bands, k, gen, x.device, x.dtype)
    pi = pi * valid[None].to(pi.dtype)
    pi = pi / pi.sum(1, keepdim=True).clamp_min(eps)
    rms_x = x.detach().pow(2).mean(dim=(1, 2, 3)).sqrt()
    target = s * rms_x * (beta.sqrt() if beta is not None else 1.0)
    delta = (pi.sqrt().t()[:, :, None, None, None] * u).sum(0)
    # u_k tam dik olduğundan rms(delta)=1 (pi toplamı 1); yine de kayan nokta için son normalizasyon
    r = delta.pow(2).mean(dim=(1, 2, 3)).sqrt().detach()
    scale = torch.where(r > eps, target / r.clamp_min(eps), torch.zeros_like(r))
    return delta * scale[:, None, None, None]


@torch.no_grad()
def band_energy_share(delta, k=4):
    """Gerçek uzay enerjisinin radyal bantlara payı (Hermitian ağırlıklı Parseval); (b,K), toplam 1."""
    b, c, h, w = delta.shape
    F = torch.fft.rfft2(delta.double(), norm="ortho")
    wt = herm_weights(w, F.shape[-1], delta.device).double()
    p = (F.abs() ** 2 * wt).sum(1)  # (b,h,wf)
    bands = radial_bands(h, w, k, delta.device)
    out = torch.stack([p[:, bands == j].sum(1) for j in range(k)], 1)
    return out / out.sum(1, keepdim=True).clamp_min(1e-30)


def white_pi(h, w, k=4):
    """Gerçek uzayda beyaz gürültünün beklenen bant enerji payı = bant başına Hermitian ağırlıklı katsayı sayısı / hw."""
    bands = radial_bands(h, w, k)
    wt = herm_weights(w, w // 2 + 1)[None, :].expand(h, -1)
    n = torch.stack([wt[bands == j].sum() for j in range(k)])
    return n / n.sum()
