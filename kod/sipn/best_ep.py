import json, glob, os, sys
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
    r = json.load(open(f))
    print(os.path.basename(f), "best_ep", r["best_epoch"], "valid_son", round(r["log"][-1]["valid"]["fused"], 3), "test", round(r["test_clean"]["fused"] * 100, 2))
