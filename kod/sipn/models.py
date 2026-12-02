"""Kodlayıcılar, füzyon modeli ve gürültü modülleri.

Gürültü, her modalitenin ara özellik haritasına (stem çıkışı, 64x14x14) eklenir;
ardından bir conv bloğu ve global ortalama havuzlama gelir. Conv bloğu gereklidir:
doğrudan GAP uygulansaydı DC dışındaki frekans bantlarına eklenen sıfır ortalamalı
gürültü havuzlamada yok olurdu.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

C = 64  # özellik kanal sayısı


def conv_bn(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class ImageStem(nn.Module):  # 1x28x28 -> Cx14x14
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv_bn(1, 32), conv_bn(32, C, s=2))

    def forward(self, x):
        return self.net(x)


class AudioStem(nn.Module):  # 1x112x112 -> Cx14x14
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv_bn(1, 32, 5, 2), conv_bn(32, 32, s=2), conv_bn(32, C, s=2))

    def forward(self, x):
        return self.net(x)


class Head(nn.Module):  # Cx14x14 -> C
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv_bn(C, C), conv_bn(C, C, s=2))

    def forward(self, h):
        return self.net(h).mean(dim=(2, 3))


def radial_bands(h, w, k, device):
    """rfft2 ızgarası (h, w//2+1) için 0..k-1 arası radyal bant indeksi."""
    fy = torch.fft.fftfreq(h, device=device).abs()
    fx = torch.fft.rfftfreq(w, device=device)
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / math.sqrt(0.5)  # [0,1]
    return torch.clamp((r * k).long(), max=k - 1)


class SpectralNoise(nn.Module):
    """Öğrenilen, bant bazlı faydalı gürültü (SIPN). k=1 -> bantsız (PiNI tarzı) varyant.

    sigma_{m,k}(x) = sigma_max * sigmoid(MLP([GAP(h), log rho]))
    Gürültü: H_f + sigma_k * rms(h) * (e_r + i e_i), e ~ N(0,1), sonra irfft2.
    KL: KL(N(0, sigma^2) || N(0, sigma0^2)) bantlar üzerinde ortalama.
    """

    def __init__(self, k=4, use_rho=True, sigma_max=1.0, sigma0=0.3, ch=C):
        super().__init__()
        self.k, self.use_rho, self.sigma_max, self.sigma0 = k, use_rho, sigma_max, sigma0
        self.gen = nn.Sequential(nn.Linear(ch + 1, 64), nn.ReLU(inplace=True), nn.Linear(64, k))
        nn.init.zeros_(self.gen[-1].weight)
        nn.init.constant_(self.gen[-1].bias, -2.0)  # başlangıç sigma ~ 0.12*sigma_max
        self.last_sigma = None

    def forward(self, h, log_rho):
        b, c, H, W = h.shape
        z = h.mean(dim=(2, 3))
        r = log_rho if self.use_rho else torch.zeros_like(log_rho)
        sigma = self.sigma_max * torch.sigmoid(self.gen(torch.cat([z, r[:, None]], 1)))  # (b,k)
        self.last_sigma = sigma.detach()
        band = radial_bands(H, W, self.k, h.device)  # (H, W//2+1)
        s_map = sigma[:, band][:, None]  # (b,1,H,W//2+1)
        rms = h.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().detach()
        Hf = torch.fft.rfft2(h.float(), norm="ortho")
        eps = torch.complex(torch.randn_like(Hf.real), torch.randn_like(Hf.real)) / math.sqrt(2)
        h_noisy = torch.fft.irfft2(Hf + s_map * rms * eps, s=(H, W), norm="ortho")
        kl = (math.log(self.sigma0) - torch.log(sigma + 1e-8) + sigma ** 2 / (2 * self.sigma0 ** 2) - 0.5).mean()
        return h_noisy, kl


class GradReverse(torch.autograd.Function):
    """İleri yönde birim; geri yönde gradyanı -1 ile çarpar. Üreteç CE'yi en büyükler, kodlayıcı en küçükler (min-max)."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


class BudgetSpectralNoise(nn.Module):
    """Eşit bütçeli öğrenilen girdi gürültüsü (attn_in_pin_eq; adv=True ile attn_in_adv_eq / attn_in_adv_xm).

    s ~ U(0, sigma_max) örnek başına (attn_in_rand ile aynı); pi = softmax(MLP(GAP(h))) bantlara dağıtım.
    sigma_k = s * sqrt(pi_k * N / n_k)  ->  sum_k n_k sigma_k^2 = N s^2 (beyaz gürültüyle aynı enerji, yaklaşık).
    Başlangıç pi_k = n_k / N (beyaz gürültü). KL yok. last_sigma: göreli genlik sigma_k / s (1 = beyaz).
    adv=True: üretecin logitleri GradReverse'ten geçer (üreteç CE'yi en büyükler). Tek banda çökmeyi sınırlamak için
    pi = (1 - mix) * softmax + mix * n_k / N (bütçenin en az mix kadarı beyaz kalır; enerji yine N s^2).
    beta (örnek başına, opsiyonel): modaliteler arası bütçe çarpanı; enerji beta * N s^2 olur (XModBudget).
    rule (öğrenmesiz kontroller, üreteç kullanılmaz):
      "low":  pi = (1 - mix) * [1, 0, .., 0] + mix * n_k / N  (min-max'in AV-MNIST/CREMA-D'de dayandığı sınır noktası)
      "spec": pi = (1 - mix) * P_k / sum P + mix * n_k / N, P_k = örneğin k bandındaki sinyal gücü (her bantta sabit SNR)
    """

    def __init__(self, k, sigma_max, ch, hw, adv=False, mix=0.0, rule=None):
        super().__init__()
        self.k, self.sigma_max, self.hw, self.adv, self.mix, self.rule = k, sigma_max, hw, adv, mix, rule
        n = torch.bincount(radial_bands(hw[0], hw[1], k, "cpu").flatten(), minlength=k).float()
        self.register_buffer("frac", n / n.sum(), persistent=False)
        self.gen = nn.Sequential(nn.Linear(ch, 64), nn.ReLU(inplace=True), nn.Linear(64, k))
        nn.init.zeros_(self.gen[-1].weight)
        with torch.no_grad():
            self.gen[-1].bias.copy_(torch.log(self.frac))
        self.last_sigma = None

    def forward(self, h, log_rho=None, beta=None):
        b, c, H, W = h.shape
        bands = radial_bands(H, W, self.k, h.device)
        Hf = torch.fft.rfft2(h.float(), norm="ortho")
        if self.rule == "low":
            p = torch.zeros(b, self.k, device=h.device)
            p[:, 0] = 1.0
        elif self.rule == "spec":
            pw = Hf.abs().pow(2).sum(1).flatten(1)  # (b, H*Wf)
            p = torch.zeros(b, self.k, device=h.device).index_add_(1, bands.flatten(), pw)
            p = p / p.sum(1, keepdim=True).clamp_min(1e-12)
        else:
            z = self.gen(h.mean(dim=(2, 3)))
            if self.adv:
                z = GradReverse.apply(z)
            p = torch.softmax(z, 1)
        pi = (1 - self.mix) * p + self.mix * self.frac
        rel = torch.sqrt(pi / self.frac)  # (b,k)
        if beta is not None:
            rel = rel * beta.sqrt()[:, None]
        self.last_sigma = rel.detach()
        s = self.sigma_max * torch.rand(b, 1, device=h.device)
        s_map = (s * rel)[:, bands][:, None]
        rms = h.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().detach()
        eps = torch.complex(torch.randn_like(Hf.real), torch.randn_like(Hf.real)) / math.sqrt(2)
        return torch.fft.irfft2(Hf + s_map * rms * eps, s=(H, W), norm="ortho"), torch.zeros((), device=h.device)


class XModBudget(nn.Module):
    """Modaliteler arası min-max bütçe (attn_in_adv_xm). beta_m = 2 * [(1 - mix) * softmax(z)_m + mix / 2], sum beta = 2.

    Toplam enerji iki modalitede bağımsız beyaz gürültünün toplamına eşit kalır; üreteç (GradReverse) CE'yi en
    büyükleyecek şekilde bütçeyi modaliteler arasında kaydırır. Başlangıç beta = (1, 1). last_beta: (img, aud) ortalaması.
    """

    def __init__(self, ch, mix=0.5):
        super().__init__()
        self.mix = mix
        self.gen = nn.Sequential(nn.Linear(ch["img"] + ch["aud"], 32), nn.ReLU(inplace=True), nn.Linear(32, 2))
        nn.init.zeros_(self.gen[-1].weight)
        nn.init.zeros_(self.gen[-1].bias)
        self.last_beta = None

    def forward(self, x):
        z = GradReverse.apply(self.gen(torch.cat([x["img"].mean(dim=(2, 3)), x["aud"].mean(dim=(2, 3))], 1)))
        beta = 2 * ((1 - self.mix) * torch.softmax(z, 1) + self.mix / 2)
        self.last_beta = beta.detach().mean(0)
        return {"img": beta[:, 0], "aud": beta[:, 1]}


class FusionNet(nn.Module):
    def __init__(self, n_cls=10):
        super().__init__()
        self.stem = nn.ModuleDict({"img": ImageStem(), "aud": AudioStem()})
        self.head = nn.ModuleDict({"img": Head(), "aud": Head()})
        self.cls = nn.Linear(2 * C, n_cls)
        # Tek modlu sondalar: ayrık (detach) özelliklerle eğitilir, kodlayıcıyı etkilemez.
        self.probe = nn.ModuleDict({"img": nn.Linear(C, n_cls), "aud": nn.Linear(C, n_cls)})
        self.noise = None  # nn.ModuleDict veya None

    def stems(self, img, aud):
        return {"img": self.stem["img"](img), "aud": self.stem["aud"](aud)}
