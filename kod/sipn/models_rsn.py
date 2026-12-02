"""Rastgele spektrumlu eşit bütçeli girdi gürültüsü (RSN / RWN), 30 Kasım 2026.

Gerekçe (ölçümlerden): (i) beyaz gürültüyle eğitilen ağ en alt banttaki gürültüye hassas kalıyor (bant testi: AV-MNIST görüntü 9.7, AVE 35.4 puan kayıp),
oysa görülmemiş bozulmalar (bulanıklık, pembe gürültü) enerjilerinin %64-95'ini en alt bantta taşıyor; (ii) öğrenilen/min-max dağıtım sabit kurallardan iyi değil;
(iii) rastgele seviye (s ~ U(0,1)) tek başına büyük kazanç veriyor. Öğrenmesiz yeni kural: seviyeye ek olarak GÜRÜLTÜNÜN RENGİ de örnek başına rastgele seçilir,
pi ~ Dirichlet(alpha * 1_B)  (alpha = 1, önceden sabit, ayarlanmadı). Toplam enerji beyaz gürültüyle aynı (eşit bütçe): sum_b n_b sigma_b^2 = N (s rms)^2.

domain = "fft":  rfft2 üzerinde K=4 radyal bant (BudgetSpectralNoise ile aynı bantlar), karmaşık gürültü.
domain = "haar": ortonormal 2B Haar dalgacık dönüşümü, J=3 düzey: LL3 + 3 yön x 3 düzey detay = 10 alt bant (konumsal yerelleşme + yön); gerçek gürültü.
  Boyutlar 8'in katına tekrarlı dolguyla tamamlanır ve gürültü eklendikten sonra kırpılır.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import radial_bands


def haar_fwd(x):
    a, b = x[..., 0::2, :], x[..., 1::2, :]
    lo, hi = (a + b) / math.sqrt(2), (a - b) / math.sqrt(2)
    ll, lh = lo[..., 0::2] , lo[..., 1::2]
    hl, hh = hi[..., 0::2], hi[..., 1::2]
    # sütun yönü
    return ((ll + lh) / math.sqrt(2), (ll - lh) / math.sqrt(2), (hl + hh) / math.sqrt(2), (hl - hh) / math.sqrt(2))


def haar_inv(ll, lh, hl, hh):
    s2 = math.sqrt(2)
    l0, l1 = (ll + lh) / s2, (ll - lh) / s2      # lo satırı: sütun çiftleri
    h0, h1 = (hl + hh) / s2, (hl - hh) / s2
    b, c, h, w = ll.shape
    lo = torch.stack([l0, l1], dim=-1).reshape(b, c, h, 2 * w)
    hi = torch.stack([h0, h1], dim=-1).reshape(b, c, h, 2 * w)
    a, bb = (lo + hi) / s2, (lo - hi) / s2
    return torch.stack([a, bb], dim=-2).reshape(b, c, 2 * h, 2 * w)


class RandomSpectrumNoise(nn.Module):
    def __init__(self, k, sigma_max, hw, domain="fft", alpha=1.0, levels=3):
        super().__init__()
        self.k, self.sigma_max, self.domain, self.alpha, self.levels = k, sigma_max, domain, alpha, levels
        self.hw = tuple(hw)
        if domain == "fft":
            n = torch.bincount(radial_bands(hw[0], hw[1], k, "cpu").flatten(), minlength=k).float()
            self.nb = k
        else:
            Hp, Wp = [int(math.ceil(v / 2 ** levels) * 2 ** levels) for v in hw]
            cnt = [(Hp // 2 ** levels) * (Wp // 2 ** levels)]
            for j in range(levels, 0, -1):
                cnt += [(Hp // 2 ** j) * (Wp // 2 ** j)] * 3
            n = torch.tensor(cnt, dtype=torch.float32)
            self.nb = len(cnt)
            self.pad = (Hp - hw[0], Wp - hw[1])
        self.register_buffer("frac", n / n.sum(), persistent=False)
        self.register_buffer("ncoef", n, persistent=False)
        self.last_sigma = None

    def _pi(self, b, dev):
        g = torch.distributions.Gamma(torch.full((self.nb,), self.alpha, device=dev), torch.ones(self.nb, device=dev)).sample((b,))
        return g / g.sum(1, keepdim=True).clamp_min(1e-12)

    def forward(self, h, log_rho=None, beta=None):
        b, c, H, W = h.shape
        pi = self._pi(b, h.device)
        rel = torch.sqrt(pi / self.frac)  # (b, nb): göreli genlik (beyaz = 1)
        if beta is not None:
            rel = rel * beta.sqrt()[:, None]
        self.last_sigma = rel.detach()
        s = self.sigma_max * torch.rand(b, 1, device=h.device)
        rms = h.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().detach()
        if self.domain == "fft":
            bands = radial_bands(H, W, self.k, h.device)
            Hf = torch.fft.rfft2(h.float(), norm="ortho")
            s_map = (s * rel)[:, bands][:, None]
            eps = torch.complex(torch.randn_like(Hf.real), torch.randn_like(Hf.real)) / math.sqrt(2)
            return torch.fft.irfft2(Hf + s_map * rms * eps, s=(H, W), norm="ortho"), torch.zeros((), device=h.device)
        x = F.pad(h.float(), (0, self.pad[1], 0, self.pad[0]), mode="replicate") if (self.pad[0] or self.pad[1]) else h.float()
        det, cur = [], x
        for _ in range(self.levels):
            ll, lh, hl, hh = haar_fwd(cur)
            det.append((lh, hl, hh)); cur = ll
        sc = (s * rel)[:, :, None, None, None] * rms[:, None]  # (b, nb, 1,1,1) -> broadcast
        cur = cur + sc[:, 0] * torch.randn_like(cur)
        idx = 1
        out = []
        for j in range(self.levels - 1, -1, -1):  # düzey 3 (en kaba) ... 1 (en ince) sırası: alt bant dizini frac ile aynı
            lh, hl, hh = det[j]
            out.append((lh + sc[:, idx] * torch.randn_like(lh), hl + sc[:, idx + 1] * torch.randn_like(hl), hh + sc[:, idx + 2] * torch.randn_like(hh)))
            idx += 3
        for lh, hl, hh in out:
            cur = haar_inv(cur, lh, hl, hh)
        return cur[..., :H, :W], torch.zeros((), device=h.device)
