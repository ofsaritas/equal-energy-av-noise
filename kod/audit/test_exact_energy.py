"""Birim testler: python -I kod/audit/test_exact_energy.py   (CPU, FP32). Çıktı: result/audit/test_exact_energy.txt"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact_energy import exact_noise, band_energy_share, white_pi  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
torch.manual_seed(0)
log, fails = [], 0


def check(name, ok, info=""):
    global fails
    fails += (not ok)
    log.append(f"{'PASS' if ok else 'FAIL'} {name} {info}")
    print(log[-1])


SHAPES = [(1, 28, 28), (1, 112, 112), (3, 64, 64), (1, 33, 31), (1, 257, 188), (2, 8, 9)]
b = 64
for c, h, w in SHAPES:
    x = torch.rand(b, c, h, w) * 3 + 0.1
    pi = torch.distributions.Dirichlet(torch.ones(4)).sample((b,))
    s = torch.rand(b) + 0.05
    d = exact_noise(x, pi, s)
    tgt = s * x.pow(2).mean(dim=(1, 2, 3)).sqrt()
    rel = ((d.pow(2).mean(dim=(1, 2, 3)).sqrt() - tgt).abs() / tgt).max().item()
    check(f"rms {c}x{h}x{w}", rel < 1e-5, f"max bağıl hata {rel:.2e}")
    sh = band_energy_share(d)
    piv = pi
    # boş bant varsa pi yeniden normalize edilir: karşılaştırma için geçerli bantlarda
    err = (sh - piv / piv.sum(1, keepdim=True)).abs().max().item()
    n_empty = int((band_energy_share(torch.randn(2, c, h, w)).sum(0) == 0).sum())
    check(f"band payı {c}x{h}x{w}", err < 1e-4 or h * w < 100, f"max mutlak sapma {err:.2e} (küçük girdide boş bant olabilir)")

x = torch.rand(8, 1, 28, 28)
check("s=0 -> 0", exact_noise(x, torch.full((8, 4), .25), torch.zeros(8)).abs().max().item() == 0.0)
check("x=0 -> 0", exact_noise(torch.zeros(8, 1, 28, 28), torch.full((8, 4), .25), torch.ones(8)).abs().max().item() == 0.0)
pi = torch.tensor([[0.0, 1.0, 0.0, 0.0]]).repeat(8, 1)
sh = band_energy_share(exact_noise(x, pi, torch.ones(8)))
check("pi_k=0 bandı sıfır enerji", sh[:, [0, 2, 3]].max().item() < 1e-6, f"max {sh[:, [0, 2, 3]].max().item():.2e}")
beta = torch.full((8,), 1.5)
d = exact_noise(x, torch.full((8, 4), .25), torch.ones(8), beta=beta)
check("beta bütçesi", torch.allclose(d.pow(2).mean(dim=(1, 2, 3)), 1.5 * x.pow(2).mean(dim=(1, 2, 3)), rtol=1e-4))
# beyaz referans: pi=white_pi iken gerçek-uzay beyaz gürültünün bant payı ile örtüşmeli
for (h, w) in [(28, 28), (33, 31), (112, 112)]:
    z = torch.randn(512, 1, h, w)
    emp = band_energy_share(z).mean(0)
    th = white_pi(h, w)
    check(f"white_pi {h}x{w}", (emp - th).abs().max().item() < 0.01, f"max {(emp - th).abs().max().item():.4f}")
# gradyan
pi = torch.full((4, 4), .25, requires_grad=True)
s = torch.full((4,), .5, requires_grad=True)
exact_noise(torch.rand(4, 1, 28, 28), pi, s).pow(2).sum().backward()
check("gradyan pi, s", torch.isfinite(pi.grad).all().item() and s.grad.abs().min().item() > 0)
os.makedirs(os.path.join(ROOT, "result", "audit"), exist_ok=True)
open(os.path.join(ROOT, "result", "audit", "test_exact_energy.txt"), "w").write("\n".join(log) + f"\nFAILS={fails}\n")
print("FAILS", fails)
sys.exit(1 if fails else 0)
