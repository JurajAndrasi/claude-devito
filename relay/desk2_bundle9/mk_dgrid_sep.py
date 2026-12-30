"""python mk_dgrid_sep.py dgrid_run_sbp.py dgrid_run_sep.py      (desk 2, E9; after mk_dgrid_sbp.py 88d454bc)
1. the k_I + 1 rows of the sbp coupling also build with FD_FINE_XCONTIG=1 (explicit loop order, E4);
2. FD_DG_SEP=1: coarse -> fine interpolation as an x pass into a (fine x, coarse y) plane and a y pass: 4 + 4 instead of 16 terms, round-off only.
Unset = unchanged operators (sbp or not)."""
import sys
s = open(sys.argv[1]).read()


def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:80])
    s = s.replace(a, b)


rep("SBP = os.environ.get('FD_DG_COUPLE', '') == 'sbp' ", "SEP = os.environ.get('FD_DG_SEP', '0') == '1'                         # E9; read before build() clears FD_DG_*\nSBP = os.environ.get('FD_DG_COUPLE', '') == 'sbp' ")
rep("X_c2f[ph].append(Eq(FF[nm][ft + 1 if ph == 'v' else ft, fx, fy, KI + 1], val))",
    "X_c2f[ph].append(Fn.get('XC_EQ', Eq)(FF[nm][ft + 1 if ph == 'v' else ft, fx, fy, KI + 1], val))")
rep("val = sum(WX[a][fx] * WY[c][fy] * b[fix[fx] + a, fiy[fy] + c] for a in range(4) for c in range(4))",
    "val = c2f_val(ph, b, fix, fiy, WX, WY)", 2)
rep("BUF, X_c2f, X_cpack = {}, {'v': [], 's': []}, {'v': [], 's': []}\n", '''BUF, X_c2f, X_cpack = {}, {'v': [], 's': []}, {'v': [], 's': []}
qc = Dimension(name='qc')                                         # E9 (desk 2)
def c2f_val(ph, b, fix, fiy, WX, WY):
    """bicubic value of the coarse plane b at fine (fx, fy); FD_DG_SEP=1: through the plane q (fine x, coarse y)"""
    if not SEP:
        return sum(WX[a][fx] * WY[c][fy] * b[fix[fx] + a, fiy[fy] + c] for a in range(4) for c in range(4))
    xc = bool(Fn.get('XC', False))                                    # x contiguous fine grid: q as [y][x], else [x][y]
    q = Function(name=f'q{b.name}', shape=(ncy, nfx) if xc else (nfx, ncy), dimensions=(qc, fx) if xc else (fx, qc))
    at = (lambda i, j: q[j, i]) if xc else (lambda i, j: q[i, j])
    from devito.ir.equations.algorithms import IgnoreDimSort as _IDS
    X_c2f[ph].append(Eq(at(fx, qc), sum(WX[a][fx] * b[fix[fx] + a, qc] for a in range(4)), **(dict(implicit_dims=_IDS((qc, fx))) if xc else {})))
    return sum(WY[c][fy] * at(fx, fiy[fy] + c) for c in range(4))
''')
open(sys.argv[2], 'w').write(s)
