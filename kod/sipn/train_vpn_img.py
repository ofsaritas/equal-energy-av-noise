"""VPN (Zhang ve ark., arXiv 2306.07651) yazarların kendi düzeneğinde + aynı enerjili rastgele gürültü kontrolü.
Resmî kod (github.com/hyzhang98/VPN; 1 Aralık 2026'da okundu) temel alınarak yeniden yazıldı.
Ön kayıt: ../../ai_md/vpn_resmi_onkayit.md
Yöntemler: base | randpix | vpn | match (match için --match_from <aynı tohumun vpn json'u>)."""
import argparse, hashlib, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets


def load(name, root, dev):
    cls, sub, n_valid = {"fashion": (datasets.FashionMNIST, "fashion-mnist", 10000),
                         "cifar10": (datasets.CIFAR10, "cifar-10", 5000)}[name]
    out = []
    for train in (True, False):
        d = cls(os.path.join(root, sub), train=train, download=False)
        x = torch.as_tensor(np.asarray(d.data))
        x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
        out.append(((x.float() / 255.0).to(dev), torch.as_tensor(np.asarray(d.targets)).long().to(dev)))
    (xtr, ytr), test = out
    n = len(ytr) - n_valid
    return {"train": (xtr[:n], ytr[:n]), "valid": (xtr[n:], ytr[n:]), "test": test}


class DNN3(nn.Module):
    def __init__(self, d, n_out):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(d, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, n_out))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cin, c, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.short = nn.Sequential()
        if stride != 1 or cin != c:
            self.short = nn.Sequential(nn.Conv2d(cin, c, 1, stride, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(out)) + self.short(x))


class ResNet18(nn.Module):
    def __init__(self, cin, n_cls):
        super().__init__()
        layers, c_prev = [nn.Conv2d(cin, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU()], 64
        for c, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers += [Block(c_prev, c, stride), Block(c, c, 1)]
            c_prev = c
        self.body = nn.Sequential(*layers)
        self.fc = nn.Linear(512, n_cls)

    def forward(self, x):
        return self.fc(self.body(x).mean(dim=(2, 3)))


class Generator(nn.Module):
    """Resmî GaussianNoiseGeneratorDNN3: çıktının mutlak değeri diyagonal std; ortalama sıfır."""

    def __init__(self, d):
        super().__init__()
        self.net = DNN3(d, d)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.002)
                nn.init.zeros_(m.bias)

    def forward(self, x, y, n_cls, coeff=0.01):
        return self.net(x + (y.float() / (n_cls - 1) * coeff)[:, None, None, None]).abs().view_as(x)


def make_noise(method, gen, x, y, n_cls, std, g=None):
    if method == "base":
        return torch.zeros_like(x)
    z = torch.randn(x.shape, device=x.device, generator=g)
    if method == "vpn":
        return z * gen(x, y, n_cls)
    if method == "match":
        return std * z
    # randpix: piksel konumlarının %10'u (kanallar birlikte), standart Gauss
    mask = torch.rand(len(x), 1, x.shape[2], x.shape[3], device=x.device, generator=g) < 0.1
    return z * mask


def rms(t):
    return t.flatten(1).pow(2).mean(1).sqrt()


@torch.no_grad()
def accuracy(net, gen, split, method, std, n_cls, noise_on, bs=500):
    net.eval()
    x, y = split
    g = torch.Generator(device=x.device).manual_seed(4321)
    correct = 0
    for i in range(0, len(y), bs):
        xb, yb = x[i:i + bs], y[i:i + bs]
        if not noise_on or method == "base":
            pred = net(xb).argmax(1)
        elif method == "vpn":  # Algoritma 2 / resmî test2: her aday sınıf için gürültü
            score = torch.empty(len(yb), n_cls, device=x.device)
            for c in range(n_cls):
                e = make_noise(method, gen, xb, torch.full_like(yb, c), n_cls, std, g)
                score[:, c] = net(xb + e).softmax(1)[:, c]
            pred = score.argmax(1)
        else:
            pred = net(xb + make_noise(method, gen, xb, yb, n_cls, std, g)).argmax(1)
        correct += (pred == yb).sum().item()
    net.train()
    return correct / len(y)


@torch.no_grad()
def leakage(net, gen, split, n_cls, bs=500):
    """Sınıflandırıcı yalnız gürültüyü görür; üretece doğru etiket ya da rastgele yanlış etiket verilir."""
    net.eval()
    x, y = split
    g = torch.Generator(device=x.device).manual_seed(99)
    acc_true = agree_wrong = 0
    for i in range(0, len(y), bs):
        xb, yb = x[i:i + bs], y[i:i + bs]
        wrong = (yb + 1 + torch.randint(0, n_cls - 1, yb.shape, device=x.device, generator=g)) % n_cls
        acc_true += (net(make_noise("vpn", gen, xb, yb, n_cls, None, g)).argmax(1) == yb).sum().item()
        agree_wrong += (net(make_noise("vpn", gen, xb, wrong, n_cls, None, g)).argmax(1) == wrong).sum().item()
    net.train()
    return {"acc_cond_true": acc_true / len(y), "pred_equals_wrong_cond": agree_wrong / len(y), "chance": 1 / n_cls}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="dataset/vpn_resmi")
    p.add_argument("--dataset", choices=["fashion", "cifar10"], required=True)
    p.add_argument("--base", choices=["dnn3", "resnet18"], default="dnn3")
    p.add_argument("--method", choices=["base", "randpix", "vpn", "match"], required=True)
    p.add_argument("--setting", choices=["A", "B"], default="A")
    p.add_argument("--epochs", type=int, default=0, help="0: ön kayıttaki değer")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--match_from", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if os.environ.get("GPU_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_FRAC"]))
    lr = 0.1 if args.setting == "A" else 0.001
    epochs = args.epochs or (200 if args.setting == "A" else (40 if args.base == "dnn3" else 100))
    bs, n_cls = 256, 10

    torch.manual_seed(args.seed)
    dev = "cuda"
    data = load(args.dataset, args.root, dev)
    x_tr, y_tr = data["train"]
    d = math.prod(x_tr.shape[1:])
    net = (DNN3(d, n_cls) if args.base == "dnn3" else ResNet18(x_tr.shape[1], n_cls)).to(dev)
    gen = Generator(d).to(dev) if args.method == "vpn" else None
    params = list(net.parameters()) + (list(gen.parameters()) if gen is not None else [])
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    order = torch.Generator(device=dev).manual_seed(args.seed)

    match = None
    if args.method == "match":
        src = json.load(open(args.match_from))
        assert src["method"] == "vpn" and src["seed"] == args.seed and src["epochs"] == epochs
        assert (src["args"]["dataset"], src["args"]["base"], src["args"]["setting"]) == (args.dataset, args.base, args.setting)
        match = [e["noise_rms"] for e in src["log"]]

    log, t0 = [], time.time()
    for ep in range(epochs):
        std = match[ep] if match else None
        perm = torch.randperm(len(y_tr), device=dev, generator=order)
        tot = torch.zeros((), device=dev)
        n_sum = torch.zeros((), device=dev)
        x_sum = torch.zeros((), device=dev)
        for i in range(0, len(y_tr), bs):
            idx = perm[i:i + bs]
            x, y = x_tr[idx], y_tr[idx]
            e = make_noise(args.method, gen, x, y, n_cls, std)
            loss = F.cross_entropy(net(x + e), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                tot += loss.detach() * len(y)
                n_sum += rms(e).sum()
                x_sum += rms(x).sum()
        sched.step()
        rec = {"epoch": ep, "train_loss": tot.item() / len(y_tr), "noise_rms": n_sum.item() / len(y_tr),
               "x_rms": x_sum.item() / len(y_tr)}
        assert math.isfinite(rec["train_loss"]), f"kayıp sonlu değil, epoch {ep}"
        if (ep + 1) % 10 == 0 or ep == 0 or ep == epochs - 1:
            rec["valid_off"] = accuracy(net, gen, data["valid"], args.method, rec["noise_rms"], n_cls, False)
            print(f"ep{ep} loss {rec['train_loss']:.4f} noise/x {rec['noise_rms']/rec['x_rms']:.4f} valid {rec['valid_off']:.4f}", flush=True)
        log.append(rec)

    std = match[-1] if match else None
    res = {"method": args.method, "seed": args.seed, "epochs": epochs, "lr": lr, "args": vars(args),
           "code_sha256_16": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16],
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
           "test_off": accuracy(net, gen, data["test"], args.method, std, n_cls, False),
           "test_on": accuracy(net, gen, data["test"], args.method, std, n_cls, True),
           "noise_ratio_last": log[-1]["noise_rms"] / log[-1]["x_rms"],
           "train_seconds": time.time() - t0, "log": log}
    if gen is not None:
        res["leakage"] = leakage(net, gen, data["test"], n_cls)
        with torch.no_grad():
            gen.eval()
            xt, yt = data["test"]
            sig = torch.cat([gen(xt[i:i + 500], yt[i:i + 500], n_cls) for i in range(0, len(yt), 500)])
            res["sigma_map_mean"] = sig.mean(0).flatten().tolist()
            res["x_mean_map"] = xt.mean(0).flatten().tolist()
            a, b = sig.flatten(1), xt.flatten(1)
            a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
            res["corr_sigma_pixel"] = ((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)).mean().item()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"))
    print("TEST off", res["test_off"], "on", res["test_on"], "noise/x", res["noise_ratio_last"], "sn", round(res["train_seconds"]))


if __name__ == "__main__":
    main()
