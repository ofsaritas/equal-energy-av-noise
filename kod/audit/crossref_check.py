"""refs.bib kayitlarini Crossref (DOI ajansinin kayit defteri) ile karsilastirir. Salt okunur; yalniz baslik ve yazar soyadi sorgulanir.
Kullanim: python -I kod/audit/crossref_check.py  -> result/audit/crossref_check.md"""
import re, json, urllib.parse, urllib.request, time
bib = open("tex/refs.bib", encoding="utf-8").read()
ents = re.findall(r"@(\w+)\{([^,\s]+),(.*?)\n\}?\s*(?=\n@|\n%|\Z)", bib, flags=re.S)


def fld(body, name):
    m = re.search(r"(?im)^\s*" + name + r"\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|[^,\n]*)", body)
    if not m:
        return ""
    v = m.group(1).strip().rstrip(",")
    if v.startswith("{") and v.endswith("}"):
        v = v[1:-1]
    return re.sub(r"[{}]", "", v).replace("\\'", "").strip()


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "bib-check/1.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.load(r)


out = ["# Crossref karsilastirmasi (otomatik; Crossref'te bulunmayanlar elle birincil kaynaktan bakilir)", ""]
for typ, key, body in ents:
    title = fld(body, "title")
    doi = fld(body, "doi").replace("https://doi.org/", "")
    auth = fld(body, "author")
    first = re.split(r",| and ", auth)[0].strip()
    item = None
    try:
        if doi:
            item = get("https://api.crossref.org/works/" + urllib.parse.quote(doi))["message"]
        else:
            q = urllib.parse.urlencode({"query.bibliographic": title + " " + first, "rows": 3})
            its = get("https://api.crossref.org/works?" + q)["message"]["items"]
            item = its[0] if its else None
    except Exception as e:
        out.append(f"## {key}\n- Crossref hatasi: {e}\n")
        continue
    if not item:
        out.append(f"## {key}\n- bulunamadi\n")
        continue
    ct = (item.get("title") or [""])[0]
    cc = (item.get("container-title") or [""])[0]
    yr = (item.get("issued", {}).get("date-parts") or [[None]])[0][0]
    out.append(f"## {key}")
    out.append(f"- bib : {title} | vol {fld(body,'volume')} no {fld(body,'number')} pp {fld(body,'pages')} yil {fld(body,'year')} doi {doi}")
    out.append(f"- xref: {ct} | {cc} | vol {item.get('volume','')} no {item.get('issue','')} pp {item.get('page', item.get('article-number',''))} yil {yr} doi {item.get('DOI','')}")
    out.append("- xref yazarlar: " + "; ".join((a.get("family", "") + ", " + a.get("given", "")) for a in item.get("author", [])[:12]))
    out.append("")
    time.sleep(0.3)
open("result/audit/crossref_check.md", "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out))
