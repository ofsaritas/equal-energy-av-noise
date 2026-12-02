import os
here = os.path.dirname(os.path.abspath(__file__))
p = os.path.join(here, "build_paper.py")
s = open(p, encoding="utf-8").read()
h = open(os.path.join(here, "ct_helpers.txt"), encoding="utf-8").read()
if "# ---- Bozulma-ailesi kontrastı" not in s:
    a = "# ---- ayar denetimi"
    assert s.count(a) == 1
    s = s.replace(a, h + a)
    old = "tab_exact, tab_exact_tests):"
    assert old in s
    s = s.replace(old, "tab_exact, tab_exact_tests, tab_contrast):")
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("eklendi")
else:
    print("zaten var")
