"""result/avmnist_teshis/*.json -> epoch bazlı valid doğruluğu, log ρ ve σ özetleri."""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8")

d = sys.argv[1]
eps = [0, 2, 5, 9, 14, 19, 24, 29]
for f in sorted(glob.glob(os.path.join(d, "*.json"))):
    r = json.load(open(f))
    name = os.path.basename(f)[:-5]
    L = r["log"]
    print(f"## {name}  (en iyi epoch {r['best_epoch']}, valid {r['best_valid_fused']:.4f}, "
          f"test temiz {r['test_clean']['fused']*100:.2f}, sonda img {r['test_clean']['img']*100:.2f}, "
          f"sonda aud {r['test_clean']['aud']*100:.2f})")
    print("epoch      : " + " ".join(f"{e:>6d}" for e in eps if e < len(L)))
    print("valid fused: " + " ".join(f"{L[e]['valid']['fused']:6.3f}" for e in eps if e < len(L)))
    print("valid aud  : " + " ".join(f"{L[e]['valid']['aud']:6.3f}" for e in eps if e < len(L)))
    for a in ("img", "aud"):
        if a in L[0].get("diag", {}):
            print(f"log ρ[{a}]  : " + " ".join(f"{L[e]['diag'][a]['log_rho']:6.2f}" for e in eps if e < len(L)))
            print(f"kırpık[{a}] : " + " ".join(f"{L[e]['diag'][a]['clamped_frac']:6.2f}" for e in eps if e < len(L)))
            print(f"σ[{a}] son  : " + ", ".join(f"{x:.3f}" for x in L[-1]['diag'][a]['sigma']))
    print()
