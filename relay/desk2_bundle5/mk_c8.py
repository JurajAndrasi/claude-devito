"""python mk_c8.py fs_bench.cpp fs_bench_c8.cpp   (in md5 c3cf8758)   E6 part 1: variant 8 = C with 8-point x/y derivatives (minimax, h 2.5), 4-point z.
The first variant on the command line is the reference; differences are printed per field.
Check: -DW1=1.125F -DW2=-4.16666667e-2F -DW3=0.F -DW4=0.F must give 8 = C bitwise."""
import re, sys
s = open(sys.argv[1]).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)


X = s[s.index('/* ---------------- layout x ---------------- */'):s.index('/* ---------------- setup ---------------- */')]
new = '''#ifndef W1
#define W1 1.216774F
#define W2 -0.093006F
#define W3 0.014743F
#define W4 -0.001645F
#endif
#define DF8(A,i,D) (W1*(A[i+(D)] - A[i]) + W2*(A[i+2*(D)] - A[i-(D)]) + W3*(A[i+3*(D)] - A[i-2*(D)]) + W4*(A[i+4*(D)] - A[i-3*(D)]))
#define DB8(A,i,D) (W1*(A[i] - A[i-(D)]) + W2*(A[i+(D)] - A[i-2*(D)]) + W3*(A[i+2*(D)] - A[i-3*(D)]) + W4*(A[i+3*(D)] - A[i-4*(D)]))
'''
for name, want in (('v', 6), ('psi', 8), ('sig', 8)):
    i = X.index(f'static void b_{name}_x(')
    t, n = X[i:X.index('\n}\n', i) + 3], 0
    A = r'(\w+)\[(\w)'
    for D in ('DX', 'DY'):
        t, a = re.subn(rf'C2\*\({A}-{D}\] - \1\[\2\+2\*{D}\]\) \+ C1\*\(\1\[\2\+{D}\] - \1\[\2\]\)', rf'DF8(\1, \2, {D})', t)
        t, b = re.subn(rf'C2\*\({A}-2\*{D}\] - \1\[\2\+{D}\]\) \+ C1\*\(\1\[\2\] - \1\[\2-{D}\]\)', rf'DB8(\1, \2, {D})', t)
        n += a + b
    assert n == want and not re.search(r'2\*D[XY]', t), (name, n)
    new += t.replace(f'b_{name}_x(', f'c8_{name}(', 1) + '\n'
rep('/* ---------------- setup ---------------- */', new + '/* ---------------- setup ---------------- */')
rep("(v == 'C' || v == 'D') ? 'x' : 'z'", "strchr(\"CD8HJK\", v) ? 'x' : 'z'")
rep("if (l == 'z') b_v_z(o0, o1, 0, NY, 1); else", "if (v == '8') c8_v(o0, o1, 0, NY, 1); else if (l == 'z') b_v_z(o0, o1, 0, NY, 1); else")
rep("if (l == 'z') b_psi_z(o1, 0, NY, 1); else", "if (v == '8') c8_psi(o1, 0, NY, 1); else if (l == 'z') b_psi_z(o1, 0, NY, 1); else")
rep("if (l == 'z') b_sig_z(o0, o1, 0, NY, 1); else", "if (v == '8') c8_sig(o0, o1, 0, NY, 1); else if (l == 'z') b_sig_z(o0, o1, 0, NY, 1); else")
rep('v == \'C\' ? "C  " : "D  ",', 'v == \'C\' ? "C  " : v == \'D\' ? "D  " : v == \'8\' ? "8  " : v == \'H\' ? "H  " : v == \'J\' ? "J  " : "K  ",')
rep("  fetch(l, (nt + warm)%2, v == 'r' ? ref : out);", "  const bool first = ref.empty();\n  fetch(l, (nt + warm)%2, first ? ref : out);")
rep("  if (v != 'r' && ref.size())", "  if (!first)")
rep("  if (v == 'r')\n  {\n    double m[3]", "  if (first)\n  {\n    double m[3]")
rep("double worst = 0; int kw = 0; size_t nd = 0;", "double worst = 0, pf[15]; int kw = 0; size_t nd = 0;")
rep("if (r > worst) { worst = r; kw = k; }", "pf[k] = r; if (r > worst) { worst = r; kw = k; }")
rep('nd == 0 ? " BITWISE" : "");\n', 'nd == 0 ? " BITWISE" : "");\n    printf("\\n    "); for (int k = 0; k < 15; k++) printf(" %s %.1e", FN[k], pf[k]);\n')
rep('strchr("rABCD", var[k])', 'strchr("rABCD8HJK", var[k])')
open(sys.argv[2], 'w').write(s)
