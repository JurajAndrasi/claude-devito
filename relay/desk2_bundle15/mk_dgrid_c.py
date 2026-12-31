"""python mk_dgrid_c.py dgrid_run.py dgrid_run_c.py        driver for FD_COARSE_XCONTIG=1 (E15; also on the sbp / xt variants of the driver)
python mk_dgrid_c.py rock_kernel.py rock_kernel_c.py    FD_ROCK_KERNEL for both memory orders (needs custom_kernel.py with layout(), ck_v3 or later)
Unset switches: same operators."""
import re
import sys
s = open(sys.argv[1]).read()


def rep(pat, new, lo=1, hi=1):
    global s
    s, n = re.subn(pat, new, s)
    assert lo <= n <= hi, (n, pat)


if 'def rock(' in s:
    rep(r"from custom_kernel import patch_operator\n", "from custom_kernel import layout, patch_operator\n")
    rep(r"patch_operator\(op, lambda s: rock\(s, D\), 'rock'\)", "patch_operator(op, layout(lambda s: rock(s, D)), 'rock')")
else:
    rep(r"(?m)^cx, cy, cz = [^;\n]+", "CEQ = Cn.get('XC_EQ', Eq)                                   # E15: explicit loop order if the coarse fields are [y][z][x]\n"
        "cx, cy, cz = Cn['x'], Cn['y'], Cn['z']")
    rep(r"X_cpack\[ph\]\.append\(Eq\(", "X_cpack[ph].append(CEQ(", 1, 3)
    rep(r"X_cunpack\[ph\]\.append\(Eq\(", "X_cunpack[ph].append(CEQ(", 1, 3)
open(sys.argv[2], 'w').write(s)
