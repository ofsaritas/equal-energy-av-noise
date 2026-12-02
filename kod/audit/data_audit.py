"""Veri/split grup denetimi (PROTOCOL_LOCK 4.1). Yalnız names.txt, labels.npy, split.npy ve meta.json okur (CPU, salt okunur).
Çalıştırma (proje kökünden): python -I kod/audit/data_audit.py  ->  result/audit/data_audit.{json,md}
Kontroller: örnek kimliği tekrarı, kaynak-grup (CREMA-D aktör, AVE video, VGGSound YouTube kimliği) bölmeler arası çakışması,
bölme başına sınıf dağılımı ve en küçük sınıf sayısı. Görüntü/ses içeriği (piksel) tekrarı burada ölçülmez (NOT_RUN)."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import json, os, collections
import numpy as np

R = "dataset"
SPL = {0: "train", 1: "valid", 2: "test"}
out, md = {}, ["# Veri / split grup denetimi (2 Aralık 2026)\n",
               "Yöntem: `kod/audit/data_audit.py` (names.txt + split.npy + labels.npy). Piksel/ses içerik tekrarı bu denetimde ölçülmedi (NOT_RUN).\n"]


def load(name):
    names = [l.strip() for l in open(f"{R}/{name}/names.txt", encoding="utf-8") if l.strip()]
    lab = np.load(f"{R}/{name}/labels.npy")
    sp = np.load(f"{R}/{name}/split.npy")
    return names, lab, sp


def audit(tag, names, lab, sp, group_fn, group_desc):
    n = len(lab)
    info = {"n_arrays": n, "n_names": len(names), "len_match": len(names) == n == len(sp)}
    md.append(f"\n## {tag}\n")
    md.append(f"- Örnek sayısı: labels {n}, split {len(sp)}, names {len(names)} → uzunluk eşleşmesi: **{info['len_match']}**")
    if not info["len_match"]:
        md.append("- **UYARI: names.txt satır sayısı etiket sayısından farklı; grup analizi için hizalama doğrulanamadı → UNVERIFIED**")
        out[tag] = info
        return
    cnt = collections.Counter(sp.tolist())
    info["split_counts"] = {SPL[k]: cnt[k] for k in sorted(cnt)}
    md.append(f"- Bölme boyutları: {info['split_counts']}")
    dup = [k for k, v in collections.Counter(names).items() if v > 1]
    info["duplicate_sample_ids"] = len(dup)
    md.append(f"- Yinelenen örnek kimliği: **{len(dup)}**")
    groups = [group_fn(s) for s in names]
    g2s = collections.defaultdict(set)
    for g, s in zip(groups, sp.tolist()):
        g2s[g].add(s)
    multi = {g: sorted(v) for g, v in g2s.items() if len(v) > 1}
    info["n_groups"] = len(g2s)
    info["groups_in_multiple_splits"] = len(multi)
    pairs = collections.Counter()
    for g, v in g2s.items():
        for a in v:
            for b in v:
                if a < b:
                    pairs[f"{SPL[a]}∩{SPL[b]}"] += 1
    info["group_overlap_pairs"] = dict(pairs)
    samples_in_overlap = sum(1 for g, s in zip(groups, sp.tolist()) if g in multi)
    info["samples_in_overlapping_groups"] = samples_in_overlap
    md.append(f"- Grup ({group_desc}) sayısı: {len(g2s)}; birden fazla bölmede görünen grup: **{len(multi)}** ({dict(pairs)}); bu gruplara ait örnek: {samples_in_overlap} ({100 * samples_in_overlap / n:.2f} %)")
    # test örneklerinden kaçı train grubuyla çakışıyor
    train_groups = {g for g, s in zip(groups, sp.tolist()) if s == 0}
    for sv, nm in ((1, "valid"), (2, "test")):
        idx = [i for i in range(n) if sp[i] == sv]
        shared = sum(1 for i in idx if groups[i] in train_groups)
        info[f"{nm}_samples_with_train_group"] = shared
        md.append(f"- {nm} örneklerinden train ile aynı gruptan gelen: **{shared} / {len(idx)}** ({100 * shared / max(1, len(idx)):.1f} %)")
    # sınıf dağılımı
    classes = sorted(set(lab.tolist()))
    tab = {SPL[s]: [int(((sp == s) & (lab == c)).sum()) for c in classes] for s in sorted(cnt)}
    info["class_counts_per_split"] = tab
    mins = {k: min(v) for k, v in tab.items()}
    info["min_class_count"] = mins
    md.append(f"- Sınıf sayısı {len(classes)}; bölme başına en küçük sınıf örneği: {mins}")
    for k, v in tab.items():
        md.append(f"  - {k}: {v}")
    out[tag] = info
    return groups


# CREMA-D: ad biçimi AAAA_SSS_DUY_YY  (AAAA = aktör)
names, lab, sp = load("cremad_islenmis")
audit("CREMA-D (7442 klip)", names, lab, sp, lambda s: s.split("_")[0], "aktör")
if len(set(a for a in (s.split("_")[0] for s in names))) > 0:
    a2s = collections.defaultdict(set)
    for s, p in zip(names, sp.tolist()):
        a2s[s.split("_")[0]].add(p)
    md.append(f"- Aktör bazında ayrık bölme (her aktör tek bölmede): {all(len(v) == 1 for v in a2s.values())}")

# AVE: names = YouTube video kimliği
names, lab, sp = load("ave_islenmis")
audit("AVE (4052 klip)", names, lab, sp, lambda s: s, "video kimliği")
meta = json.load(open(f"{R}/ave_islenmis/meta.json"))
md.append(f"- Hazırlama meta verisi: n_listed {meta.get('n_listed')}, n {meta.get('n')}, çoklu listeden çıkarılan {meta.get('removed_multi_listed_entries')}, birden fazla listede/sınıfta görünen video {meta.get('videos_in_several_lists_or_classes')}")

# VGGSound-30: ad = YOUTUBEID_BAŞLANGIÇ (6 haneli)
names, lab, sp = load("vgg_islenmis")
audit("VGGSound-30 (30074 klip)", names, lab, sp, lambda s: s.rsplit("_", 1)[0], "YouTube kimliği")
meta = json.load(open(f"{R}/vgg_islenmis/meta.json"))
md.append(f"- Hazırlama meta verisi: seçilen {meta.get('n_selected_in_csv')}, kullanılan {meta.get('n')}, eksik/okunamayan {meta.get('missing_or_unreadable')}, eksik parça {meta.get('parts_missing')}")
md.append("- VGGSound-30: test = yerel vggsound.csv'nin `test` etiketi (prep_vgg.py), valid = train'in rastgele %10'u (seed 0). Yerel CSV'nin resmî dağıtımla birebir aynılığı bu betikte denetlenmedi (UNVERIFIED).")
os.makedirs("result/audit", exist_ok=True)
json.dump(out, open("result/audit/data_audit.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
open("result/audit/data_audit.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
