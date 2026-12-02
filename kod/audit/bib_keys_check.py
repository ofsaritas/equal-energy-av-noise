"""Yeni bib dosyasında, şablonlardaki tüm atıf anahtarlarının bulunduğunu kontrol eder. Kullanım: python -I kod/audit/bib_keys_check.py <bib>"""
import re, sys, os
BS = chr(92)
bib = sys.argv[1]
new = open(bib, encoding="utf-8").read()
old = open("tex/refs.bib", encoding="utf-8").read()
keys = lambda s: set(re.findall(r"@\w+\{([^,\s]+),", s))
cites = set()
for f in ("tex/main_template.tex", "tex/supplement_template.tex"):
    txt = open(f, encoding="utf-8").read()
    for m in re.findall(re.escape(BS) + r"cite\w*\{([^}]*)\}", txt):
        cites |= {k.strip() for k in m.split(",")}
print("kullanılan atıf:", len(cites), "| yeni bib anahtarı:", len(keys(new)))
print("eksik:", sorted(cites - keys(new)))
print("eski bib'de olup yenide olmayan:", sorted(keys(old) - keys(new)))
print("süslü parantez dengesi:", new.count("{") - new.count("}"))
