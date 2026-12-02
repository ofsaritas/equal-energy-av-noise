"""refs.bib girdilerini Crossref'in herkese açık meta verisiyle karşılaştırır (başlık benzerliği, yıl, ilk yazar soyadı).
Çalıştırma: python -I kod/audit/verify_refs.py -> result/audit/refs_check.{json,md}. Ağ: yalnız api.crossref.org'a bibliyografik sorgu (kişisel veri yok).
DOI'si olan girdi: /works/<doi>. DOI'si olmayan: bibliyografik arama, en iyi eşleşme (başlık benzerliği >= 0.9 ve ilk yazar eşleşirse MATCH).
Sonuç etiketleri: MATCH (başlık+yıl+yazar uyumlu), PARTIAL (bazıları uyumsuz; elle bak), NOT_FOUND, ERROR. Bu araç içeriğin (iddianın) doğruluğunu değil künyenin varlığını doğrular."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import re, json, time, difflib, urllib.request, urllib.parse

UA = "bib-check/1.0"
src = open("tex/refs.bib", encoding="utf-8").read()


def field(e, n):
    m = re.search(n + r"\s*=\s*[{\"](.*?)[}\"],?\s*\n", e, re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def norm(t):
    t = re.sub(r"\\[a-zA-Z]+\{?|[{}\\'\"`]", "", t).lower()
    return re.sub(r"[^a-z0-9 ]+", " ", t).split()


def sim(a, b):
    return difflib.SequenceMatcher(None, " ".join(norm(a)), " ".join(norm(b))).ratio()


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.load(r)


def first_family(authors):
    a = authors.split(" and ")[0]
    fam = a.split(",")[0] if "," in a else a.split()[-1]
    return re.sub(r"[{}\\'\"`]", "", fam).strip().lower()


rows = []
for e in re.split(r"\n(?=@)", src):
    k = re.match(r"@(\w+)\{([^,]+),", e)
    if not k:
        continue
    key = k.group(2)
    title, year, doi, au = field(e, "title"), field(e, "year"), field(e, "doi"), field(e, "author")
    r = {"key": key, "bib_title": title, "bib_year": year, "bib_doi": doi, "bib_first_author": first_family(au) if au else ""}
    try:
        if doi:
            m = get("https://api.crossref.org/works/" + urllib.parse.quote(doi))["message"]
        else:
            q = urllib.parse.urlencode({"query.bibliographic": f"{title} {au.split(' and ')[0]}", "rows": 3})
            items = get("https://api.crossref.org/works?" + q)["message"]["items"]
            m = max(items, key=lambda it: sim(title, (it.get("title") or [""])[0])) if items else None
        if not m:
            r["status"] = "NOT_FOUND"
        else:
            ct = (m.get("title") or [""])[0]
            yrs = [str(m[f]["date-parts"][0][0]) for f in ("issued", "published-print", "published-online") if m.get(f, {}).get("date-parts", [[None]])[0][0]]
            fam = [(x.get("family") or "").lower() for x in m.get("author", [])]
            r.update({"cr_doi": m.get("DOI"), "cr_title": ct, "cr_years": sorted(set(yrs)), "cr_first_author": fam[0] if fam else "",
                      "cr_container": (m.get("container-title") or [""])[0], "title_sim": round(sim(title, ct), 3)})
            ok_t = r["title_sim"] >= 0.9
            ok_y = year in yrs if yrs else None
            ok_a = (r["bib_first_author"] in fam[:2] or any(r["bib_first_author"] in f for f in fam[:2])) if fam and au else None
            r["ok"] = {"title": ok_t, "year": ok_y, "first_author": ok_a}
            r["status"] = "MATCH" if ok_t and ok_y is not False and ok_a is not False else "PARTIAL"
    except Exception as ex:  # noqa: BLE001
        r["status"] = "ERROR"; r["error"] = repr(ex)[:150]
    rows.append(r); time.sleep(0.4)

md = ["# Kaynak künyesi doğrulama (Crossref; 2 Aralık 2026)\n",
      "Araç: `kod/audit/verify_refs.py`. **Yalnız künyenin (başlık/yıl/ilk yazar/DOI) Crossref kaydıyla uyumunu denetler; makalenin iddiasını doğrulamaz.** MATCH = başlık benzerliği ≥ 0.9 ve yıl/ilk yazar çelişmiyor. PARTIAL/NOT_FOUND/ERROR elle bakılmalı.\n",
      "| anahtar | durum | bib yıl | Crossref yıl | başlık benzerliği | Crossref DOI | not |", "|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['key']} | {r['status']} | {r['bib_year']} | {','.join(r.get('cr_years', []))} | {r.get('title_sim', '')} | {r.get('cr_doi', '')} | {r.get('error', '') or ('' if r['status'] == 'MATCH' else json.dumps(r.get('ok', {})) + ' CR başlık: ' + r.get('cr_title', '')[:70])} |")
from collections import Counter
md.append("\nÖzet: " + str(dict(Counter(r["status"] for r in rows))))
json.dump(rows, open("result/audit/refs_check.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
open("result/audit/refs_check.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
