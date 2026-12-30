"""python mk_c8z.py fs_bench_e6.cpp fs_bench_e13.cpp   (in md5 3d2db209)   E13 part 2:
variant Z = 8 with 8-point z derivatives as well (same minimax weights; rows 0 and 1 keep their W-AFDA form, the blend to 2 points at z_I is kept)
variant Y = Z with psi in fp16 (as H).      ./fs_bench_e13 889 2653 28 200 8 C8ZHY
Check: -DW1=1.125F -DW2=-4.16666667e-2F -DW3=0.F -DW4=0.F must give Z = C and Y = H bitwise (contraction off)."""
import re, sys
s = open(sys.argv[1]).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)


def body(name):
    i = s.index(f'static void {name}('); return s[i:s.index('\n}\n', i) + 3]


def z8(t, want):
    t, a = re.subn(r'C1\*p \+ C2\*\((\w+)\[a-2\*DZ\] - \1\[a\+DZ\]\)', r'DB8(\1, a, DZ)', t)
    t, b = re.subn(r'C1\*p \+ C2\*\((\w+)\[a-DZ\] - \1\[a\+2\*DZ\]\)', r'DF8(\1, a, DZ)', t)
    assert a + b == want and 'C1*p' not in t, (a, b)
    return t


def xy8(t, want):
    A, n = r'(\w+)\[(\w)', 0
    for D in ('DX', 'DY'):
        t, a = re.subn(rf'C2\*\({A}-{D}\] - \1\[\2\+2\*{D}\]\) \+ C1\*\(\1\[\2\+{D}\] - \1\[\2\]\)', rf'DF8(\1, \2, {D})', t)
        t, b = re.subn(rf'C2\*\({A}-2\*{D}\] - \1\[\2\+{D}\]\) \+ C1\*\(\1\[\2\] - \1\[\2-{D}\]\)', rf'DB8(\1, \2, {D})', t)
        n += a + b
    assert n == want and not re.search(r'2\*D[XY]', t), n
    return t


new = ''.join(z8(body(f'c8_{k}'), 3).replace(f'c8_{k}(', f'z8_{k}(', 1) + '\n' for k in ('v', 'psi', 'sig'))
new += ''.join(z8(xy8(body(f'b_{k}_H'), 8), 3).replace(f'b_{k}_H(', f'y8_{k}(', 1) + '\n' for k in ('psi', 'sig'))
i = s.index(body('b_sig_H')) + len(body('b_sig_H'))
s = s[:i] + '\n' + new + s[i:]
rep('strchr("CD8HJK", v)', 'strchr("CD8HJKZY", v)')
rep('strchr("HJK", v)) unpack', 'strchr("HJKY", v)) unpack')
rep('strchr("rABCD8HJK", var[k])', 'strchr("rABCD8HJKZY", var[k])')
rep("if (v == '8') c8_v(", "if (v == 'Z' || v == 'Y') z8_v(o0, o1, 0, NY, 1); else if (v == '8') c8_v(")
rep("if (v == '8') c8_psi(", "if (v == 'Z') z8_psi(o1, 0, NY, 1); else if (v == 'Y') y8_psi(it, o1, 0, NY, 1); else if (v == '8') c8_psi(")
rep("if (v == '8') c8_sig(", "if (v == 'Z') z8_sig(o0, o1, 0, NY, 1); else if (v == 'Y') y8_sig(it, o0, o1, 0, NY, 1); else if (v == '8') c8_sig(")
rep('v == \'J\' ? "J  " : "K  ",', 'v == \'J\' ? "J  " : v == \'Z\' ? "Z  " : v == \'Y\' ? "Y  " : "K  ",')
open(sys.argv[2], 'w').write(s)
