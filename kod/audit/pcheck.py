"""p_aofs stil denetimi (kullanıcının kural seti: F:/AA/docs/p_aofs_rules.md) için salt okunur tarama.
Kullanım: python -I kod/audit/pcheck.py [tex/main.tex | tex/supplement.tex]
Rapor eder: em/en-dash cümle ayracı, \\textbf, itemize/enumerate, \\paragraph, \\emph, \\texttt, \\footnote, dagger, ':' ve ';' (düz metinde),
yasak ifadeler, >35 kelimelik cümleler, ardışık aynı kelimeyle başlayan cümleler, label/ref eşleşmesi, caption uzunluğu, başlık/parantez sayıları."""
import re, sys, collections
f = sys.argv[1] if len(sys.argv) > 1 else "tex/main.tex"
src = open(f, encoding="utf-8").read()
BS = chr(92)
BSR = re.escape(BS)
body = src.split(BS + "begin{document}")[-1]
body = re.sub(r"%.*", "", body)
rep = collections.OrderedDict()


def add(k, v):
    rep.setdefault(k, []).append(v)


lines = body.split("\n")
# yapı
for pat, name in ((BS + "paragraph{", "paragraph başlığı"), (BS + "emph{", "emph"), (BS + "texttt{", "texttt"), (BS + "textbf{", "textbf"), (BS + "textit{", "textit"),
                  (BS + "footnote", "footnote"), (BS + "begin{itemize}", "itemize"), (BS + "begin{enumerate}", "enumerate"), (BS + "dagger", "dagger"), (BS + "url{", "url")):
    for i, l in enumerate(lines):
        if pat in l:
            add(name, i + 1)
# düz metin: tablo/caption/math dışı
prose = []
buf, incap = [], False
text = body
text = re.sub(BSR + r"begin\{(table|figure)\*?\}.*?" + BSR + r"end\{\1\*?\}", " ", text, flags=re.S)
text = re.sub(BSR + r"begin\{equation\*?\}.*?" + BSR + r"end\{equation\*?\}", " ", text, flags=re.S)
text = re.sub(r"\$[^$]*\$", " X ", text)
text = re.sub(BSR + r"(cite|ref|label|url|input|includegraphics)\w*\{[^}]*\}", " ", text)
text = re.sub(BSR + r"(sub)*section\*?\{[^}]*\}", " ", text)
text = re.sub(BSR + r"[a-zA-Z]+\*?(\[[^\]]*\])?", " ", text)
text = re.sub(r"[{}]", "", text)
paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
banned = ["it is worth noting", "it should be noted", "notably", "importantly", "furthermore", "moreover", "delve", "leverage", "comprehensive", "cutting-edge",
          "state-of-the-art", "pivotal", "intricate", "meticulous", "tapestry", "realm", "landscape", "underscore", "harness", "note that", "it can be seen that",
          "as can be observed", "it is clear that", "it is obvious that", "to the best of our knowledge", "novel", "robust", "in particular", "specifically", "additionally"]
sent_len, same_start = [], []
for pi, p in enumerate(paras):
    flat = re.sub(r"\s+", " ", p)
    for b in banned:
        for m in re.finditer(r"\b" + re.escape(b), flat, re.I):
            add("yasak: " + b, flat[max(0, m.start() - 30):m.end() + 30])
    if re.search(r"(?<![0-9]) -- |---", flat): add("tire cümle ayracı", flat[:80])
    if ":" in flat: add("iki nokta (düz metin)", re.sub(r".{0,40}(:).{0,40}", lambda m: m.group(0), flat)[:0] or flat[max(0, flat.index(":") - 40):flat.index(":") + 40])
    if ";" in flat: add("noktalı virgül (düz metin)", flat[max(0, flat.index(";") - 40):flat.index(";") + 40])
    ss = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", flat) if s.strip()]
    for s in ss:
        n = len(s.split())
        sent_len.append(n)
        if n > 35: add("cümle > 35 kelime", f"{n}: {s[:90]}")
    for a, b in zip(ss, ss[1:]):
        wa, wb = a.split()[0].lower(), b.split()[0].lower()
        if wa == wb and wa not in ("the",) or (wa == wb == "the"): same_start.append((wa, a[:40], b[:40]))
for s in same_start[:60]:
    add("ardışık aynı başlangıç", s)
# label / ref
labels = re.findall(BSR + r"label\{([^}]*)\}", src)
refs = collections.Counter(re.findall(BSR + r"ref\{([^}]*)\}", src))
for l in labels:
    if refs[l] == 0 and not l.startswith("sec:"): add("label ref'siz", l)
# caption uzunluğu
for m in re.finditer(BSR + r"caption\{((?:[^{}]|\{[^{}]*\})*)\}", src):
    n = len(re.sub(BSR + r"[a-zA-Z]+", "", m.group(1)).split())
    if n > 25: add("caption > 25 kelime", f"{n}: {m.group(1)[:60]}")
nsec = len(re.findall(BSR + r"section\{", body)); nsub = len(re.findall(BSR + r"subsection\{", body))
npar = body.count("(")
out = [f"# p_aofs taraması: {f}", f"bölüm {nsec}, alt bölüm {nsub}, düz parantez '(' sayısı {npar}, cümle sayısı {len(sent_len)}, ort. cümle uzunluğu {sum(sent_len)/max(1,len(sent_len)):.1f}"]
for k, v in rep.items():
    out.append(f"\n## {k}: {len(v)}")
    for x in v[:12]:
        out.append("  - " + str(x))
open("result/audit/pcheck_" + f.split("/")[-1].replace(".tex", "") + ".md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out[:150]))
