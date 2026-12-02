"""VPN yazarlarının iki küçük veri setini indirir (1 Aralık 2026, kullanıcı onayıyla). torchvision, dosyaların MD5 değerini denetler.
Kullanım: python -I kod/sipn/prep_vpn_data.py dataset/vpn_resmi"""
import os, sys
from torchvision import datasets

root = sys.argv[1]
for cls, sub in ((datasets.FashionMNIST, "fashion-mnist"), (datasets.CIFAR10, "cifar-10")):
    d = os.path.join(root, sub)
    os.makedirs(d, exist_ok=True)
    for train in (True, False):
        s = cls(d, train=train, download=True)
        print(sub, "train" if train else "test", len(s), s.data.shape)
