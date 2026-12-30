"""mk_dgrid_sbp.py (desk 3, F3): python mk_dgrid_sbp.py dgrid_run.py dgrid_run_sbp.py      (anchors: project copy of 23.12; every one is asserted)
FD_DG_COUPLE=sbp: energy-consistent coupling for the STRETCHED fine grid (needs FD_DG_ZST: fine dz = R h at z_I) and FD_DG_SEL=0:
 fine -> coarse: transpose of the cubic interpolation / R^2 instead of Lanczos (same rows, buffers and radius); interpolation zero-padded at the outer edge;
 coarse -> fine: one more row below z_I (index k_I + 1, in the halo) for vx vy szz and vz sxz syz; fine role 4th order in z up to z_I.
Unset = unchanged operators."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
rep("SRC = compile(open(bench).read(), str(bench), 'exec')\n",
    "SRC = compile(open(bench).read(), str(bench), 'exec')\n"
    "SBP = os.environ.get('FD_DG_COUPLE', '') == 'sbp'                    # F3; read before build() clears FD_DG_*\n"
    "assert os.environ.get('FD_DG_COUPLE', '') in ('', 'sbp')\n"
    "if SBP:\n"
    "    assert os.environ.get('FD_DG_ZST') and float(os.environ.get('FD_DG_SEL', '1')) == 0, 'FD_DG_COUPLE=sbp needs FD_DG_ZST and FD_DG_SEL=0'\n"
    "    _t = open(bench).read(); _l = [q for q in _t.splitlines() if 'fd_order=2' in q]; _n = int(os.environ.get('FD_DG_SBP_NSO2', '-1'))\n"
    "    assert _t.count('fd_order=2') == _n > 0, 'set FD_DG_SBP_NSO2 to the number of fd_order=2 below, only if ALL belong to the DG interface blend:\\n' + '\\n'.join(_l)\n"
    "    SRC_SBP = compile(_t.replace('fd_order=2', 'fd_order=4'), str(bench), 'exec')\n")
rep("        exec(SRC, ns)\n", "        exec(SRC_SBP if SBP and role == 'fine' else SRC, ns)\n")
rep("xb, yb = Dimension(name='xb'), Dimension(name='yb')", r'''if SBP:
    def iw(n_f, n_c, o):                                             # cubic Lagrange, coarse values outside the grid = 0 (then P^T has constant weights)
        xq = (np.arange(n_f) + o) / R - o; i1 = np.ceil(xq - 1e-9).astype(int) - 2; i0 = np.clip(i1, 0, n_c - 4); w = np.zeros((n_f, 4))
        for j in range(n_f):
            for a in range(4):
                if 0 <= i1[j] + a < n_c: w[j, i1[j] + a - i0[j]] = lag(xq[j], i1[j] + np.arange(4.))[a]
        return i0.astype(np.int32), w
xb, yb = Dimension(name='xb'), Dimension(name='yb')''')
rep("LZ /= LZ.sum()\n", r'''LZ /= LZ.sum()
if SBP:
    _a = np.abs(ii) / R; _T = np.where(_a < 1, (1 - _a**2) * (2 - _a) / 2, (1 - _a) * (2 - _a) * (3 - _a) / 6) / R; LZ = np.outer(_T, _T)
''')
rep("OPT = ('advanced', {})\n", r'''if SBP:                                                             # coarse row 3 (first below z_I, node and half) -> fine halo row k_I + 1
    for nm in ('vx', 'vy', 'szz') + HALF_F:
        ph = 'v' if nm[0] == 'v' else 's'; ox, oy = OXY[nm]
        b = Function(name=f'bs_{nm}', shape=(ncx, ncy), dimensions=(xb, yb)); X_cpack[ph].append(Eq(b[cx, cy], CF[nm][ct + 1, cx, cy, 3]))
        ix0, wx = iw(nfx, ncx, ox); iy0, wy = iw(nfy, ncy, oy)
        fix = Function(name=f'jx_{nm}', shape=(nfx,), dimensions=(fx,), dtype=np.int32); fix.data[:] = ix0
        fiy = Function(name=f'jy_{nm}', shape=(nfy,), dimensions=(fy,), dtype=np.int32); fiy.data[:] = iy0
        WX = [Function(name=f'ux{a}_{nm}', shape=(nfx,), dimensions=(fx,)) for a in range(4)]; WY = [Function(name=f'uy{a}_{nm}', shape=(nfy,), dimensions=(fy,)) for a in range(4)]
        for a in range(4): WX[a].data[:] = wx[:, a]; WY[a].data[:] = wy[:, a]
        val = sum(WX[a][fx] * WY[c][fy] * b[fix[fx] + a, fiy[fy] + c] for a in range(4) for c in range(4))
        X_c2f[ph].append(Eq(FF[nm][ft + 1 if ph == 'v' else ft, fx, fy, KI + 1], val))
OPT = ('advanced', {})
''')
open(sys.argv[2], 'w').write(s)
