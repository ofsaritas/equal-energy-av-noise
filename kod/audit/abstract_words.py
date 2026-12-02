"""tex/main.tex özetinin kelime sayısı (basit LaTeX temizliği). Çalıştırma: python -I kod/audit/abstract_words.py"""
import re
s = open("tex/main.tex", encoding="utf-8").read()
a = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", s, re.S).group(1)
a = re.sub(r"\\texttt\{([^}]*)\}", r"\1", a)
a = re.sub(r"\\[,%]", "", a)
a = re.sub(r"\$[^$]*\$", " X ", a)
a = re.sub(r"\\[a-zA-Z]+", "", a)
print("özet kelime sayısı:", len(a.split()))
