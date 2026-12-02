"""build_paper.py'ye ex_helpers.txt içeriğini (bir kez) ekler ve tab_exact / tab_exact_tests'i tablo listesine kaydeder."""
import os
here = os.path.dirname(os.path.abspath(__file__))
p = os.path.join(here, "build_paper.py")
s = open(p, encoding="utf-8").read()
h = open(os.path.join(here, "ex_helpers.txt"), encoding="utf-8").read()
if "# ---- Kesin enerjili yeniden test" not in s:
    a = "# ---- ayar denetimi"
    assert s.count(a) == 1
    s = s.replace(a, h + a)
    old = "for f in (tab_c_main, tab_c_pairs, tab_vpn, tab_vpn_pairs, tab_vpn_grid, tab_vpn_resmi):"
    assert old in s
    s = s.replace(old, "for f in (tab_c_main, tab_c_pairs, tab_vpn, tab_vpn_pairs, tab_vpn_grid, tab_vpn_resmi, tab_exact, tab_exact_tests):")
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("eklendi")
else:
    print("zaten var")
