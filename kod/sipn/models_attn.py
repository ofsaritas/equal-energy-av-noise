"""ViT tarzı token füzyonu ve dikkat logitlerine eklenen faydalı gürültü (PIAN).

Mevcut CNN kodlayıcıların (FusionNet / CremadNet) GAP öncesi özellik haritaları token'a
çevrilir; [CLS] + görüntü token'ları + ses token'ları, sıfırdan eğitilen küçük bir
pre-LN Transformer kodlayıcıdan (ViT bloğu) geçer. Önceden eğitilmiş ViT kullanılmaz.

PIAN (Positive-Incentive Attention Noise):
  l = QK^T / sqrt(d_h)                                  (B, H, N, N)
  l' = l + sigma_{b,layer,head,g(k)} * std_k(l) * eps,  eps ~ N(0,1)
  g(k): anahtar token'ının modalitesi (görüntü / ses); [CLS] anahtarına gürültü yok.
  sigma = sigma_max * sigmoid(MLP([GAP_img, GAP_aud, log rho]))
  Önsel: N(0, sigma0_g^2), sigma0_g = sigma0 * 2 * sigmoid(gamma * log rho_g)
  rho_g: g modalitesinin diğerine göre baskınlığı (etiketsiz güven oranı).
  gamma = 0 -> düz önsel. Çıkarımda gürültü kapalıdır.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

MODS = ("img", "aud")


class Block(nn.Module):
    """Pre-LN Transformer bloğu; dikkat elle hesaplanır, böylece logitlere gürültü eklenebilir."""

    def __init__(self, d, heads, mlp):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp), nn.GELU(), nn.Linear(mlp, d))
        self.last_attn_mass = None  # (H, 3): CLS sorgusunun [CLS, görüntü, ses] anahtarlarına ayırdığı dikkat

    def forward(self, x, key_group, sigma=None, attn_drop=0.0):
        B, N, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        l = q @ k.transpose(-1, -2) / math.sqrt(self.dh)  # (B,H,N,N)
        if sigma is not None:  # (B,H,2) -> anahtar başına ölçek, [CLS] anahtarı 0
            s = torch.cat([torch.zeros_like(sigma[..., :1]), sigma], -1)[:, :, key_group]  # (B,H,N)
            l = l + s[:, :, None, :] * l.std(-1, keepdim=True).detach() * torch.randn_like(l)
        a = F.softmax(l, -1)
        with torch.no_grad():
            m = a[:, :, 0]  # CLS sorgusu (B,H,N)
            self.last_attn_mass = torch.stack([(m * (key_group == g)).sum(-1).mean(0) for g in range(3)], -1)
        if attn_drop > 0 and self.training:
            a = F.dropout(a, attn_drop)  # DropAttention tarzı eleman bazlı dikkat dropout'u
        x = x + self.proj((a @ v).transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.ln2(x))


class AttnFusion(nn.Module):
    def __init__(self, c_in, n_tok, n_cls, d=128, layers=2, heads=4, mlp=256):
        super().__init__()
        self.layers, self.heads = layers, heads
        self.proj = nn.ModuleDict({a: nn.Linear(c_in, d) for a in MODS})
        self.pos = nn.ParameterDict({a: nn.Parameter(torch.randn(1, n_tok[a], d) * 0.02) for a in MODS})
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([Block(d, heads, mlp) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_cls)
        self.register_buffer("key_group", torch.tensor([0] + [1] * n_tok["img"] + [2] * n_tok["aud"]), persistent=False)

    def forward(self, maps, sigma=None, attn_drop=0.0):
        """maps: {mod: (B,C,h,w)}; sigma: None veya (B, layers, heads, 2)."""
        t = [self.proj[a](maps[a].flatten(2).transpose(1, 2)) + self.pos[a] for a in MODS]
        x = torch.cat([self.cls_tok.expand(len(t[0]), -1, -1)] + t, 1)
        for i, blk in enumerate(self.blocks):
            x = blk(x, self.key_group, None if sigma is None else sigma[:, i], attn_drop)
        return self.out(self.ln(x[:, 0]))


class AttnNoise(nn.Module):
    """PIAN üreteci. group_aware=False -> iki modaliteye ortak tek sigma (ablasyon)."""

    def __init__(self, c_in, layers, heads, use_rho=True, group_aware=True, gamma=1.0, sigma_max=1.0, sigma0=0.3):
        super().__init__()
        self.L, self.H, self.G = layers, heads, 2 if group_aware else 1
        self.use_rho, self.gamma, self.sigma_max, self.sigma0 = use_rho, gamma, sigma_max, sigma0
        self.gen = nn.Sequential(nn.Linear(2 * c_in + 1, 64), nn.ReLU(inplace=True), nn.Linear(64, layers * heads * self.G))
        nn.init.zeros_(self.gen[-1].weight)
        nn.init.constant_(self.gen[-1].bias, -2.0)  # başlangıç sigma ~ 0.12*sigma_max
        self.last_sigma = None

    def forward(self, u, log_rho):
        """u: {mod: (B,C)} GAP özellikleri; log_rho = log(s_img/s_aud), (B,)."""
        r = log_rho if self.use_rho else torch.zeros_like(log_rho)
        sig = self.sigma_max * torch.sigmoid(self.gen(torch.cat([u["img"], u["aud"], r[:, None]], 1)))
        sig = sig.view(-1, self.L, self.H, self.G).expand(-1, -1, -1, 2)  # (B,L,H,2): [görüntü, ses]
        self.last_sigma = sig.detach().mean((1, 2))  # (B,2)
        lr = torch.stack([r, -r], 1)  # her grubun baskınlığı
        s0 = (self.sigma0 * 2 * torch.sigmoid(self.gamma * lr))[:, None, None, :].detach()
        kl = (torch.log(s0) - torch.log(sig + 1e-8) + sig ** 2 / (2 * s0 ** 2) - 0.5).mean()
        return sig, kl


def _map_body(head):
    """FusionNet.Head -> .net, CremadNet._Head -> .body (ikisi de GAP öncesi harita üretir)."""
    return head.net if hasattr(head, "net") else head.body


class AttnNet(nn.Module):
    """CNN kodlayıcı (stem + GAP'siz head) + ViT tarzı token füzyonu."""

    def __init__(self, base, c_map, n_cls, dummy, d=128, layers=2, heads=4):
        super().__init__()
        self.stem = base.stem
        self.body = nn.ModuleDict({a: _map_body(base.head[a]) for a in MODS})
        with torch.no_grad():
            n_tok = {a: self.body[a](self.stem[a](dummy[a])).shape[2:].numel() for a in MODS}
        self.n_tok = n_tok
        self.fusion = AttnFusion(c_map, n_tok, n_cls, d, layers, heads)
        self.probe = nn.ModuleDict({a: nn.Linear(c_map, n_cls) for a in MODS})
        self.noise = None  # AttnNoise veya None
        self.in_noise = None  # girdi sinyali gürültüsü: {mod: models.SpectralNoise} veya None

    def maps(self, img, aud):
        return {a: self.body[a](self.stem[a](x)) for a, x in (("img", img), ("aud", aud))}
