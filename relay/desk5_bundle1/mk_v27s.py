"""python mk_v27s.py FULL_MPI_v27j.py FULL_MPI_v27s.py    H1: FD_SO_XY = 8 (minimax, h 2.5 / 4 ppw) | 8t (Taylor): 8-point x / y derivatives, SO4 z.
FD_SO_XY_ZMAX=<m>: only node rows with depth < zmax (and the half row below each); FD_SO_XY_COARSE=1: coarse dgrid role too (all its rows);
FD_SO_XY_KEEPDT=1: keep the SO4 time step if it is below the new limit. Unset = v27j. Also applies on top of mk_v27m.py (E4)."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('# FULL_MPI_v27j.py = v27i + FD_DG_ZST', '# FULL_MPI_v27s.py = v27j + FD_SO_XY (8-point x / y derivatives; unset = v27j)\n# FULL_MPI_v27j.py = v27i + FD_DG_ZST')
rep('assert 200.0 / (fmax * h_) >= 6.0 - 1e-9, \\', "assert 200.0 / (fmax * h_) >= (4.0 if os.environ.get('FD_SO_XY') else 6.0) - 1e-9, \\")
rep('dt_max = h / (vp_cfl * np.sqrt(3) * np.sum(c_SO))\n', '''dt_max = h / (vp_cfl * np.sqrt(3) * np.sum(c_SO))
SOXY = os.environ.get('FD_SO_XY', '') if DG_ROLE != 'coarse' or os.environ.get('FD_SO_XY_COARSE') == '1' else ''   # v27s (H1)
if SOXY:
    SOXY_C = np.array({'8': (1.216774, -0.093006, 0.014743, -0.001645), '8t': (1225/1024, -245/3072, 49/5120, -5/7168)}[SOXY])
    assert SO4_COEF == 'taylor' and not MIRROR and not OOC_LT and os.environ.get('FD_SINGLE_BUF') != '1' \\
        and FREE_SURFACE == 'wafda', "FD_SO_XY: not with FD_SO4_COEF, symmetry / mirror planes, OOC, FD_SINGLE_BUF, stress imaging"
    SOXY_ZM = float(os.environ['FD_SO_XY_ZMAX']) if os.environ.get('FD_SO_XY_ZMAX') and DG_ROLE != 'coarse' else None
    _zn = ZOF(np.arange(n_z)) if ZST is not None else oz + np.arange(n_z) * h            # node depth of every row
    _wide = np.ones(n_z, bool) if SOXY_ZM is None else _zn < SOXY_ZM
    SOXY_K = np.where(_wide, SOXY_C[:, None], np.array([9/8, -1/24, 0.0, 0.0])[:, None])  # (4, n_z): same set for node and half row k
    _vw = vp_cfl
    if SOXY_ZM is not None and MED_KIND == 'layered':
        _vw = float(np.max(vp_bound(MED['vp'], MED['Qp'])[np.asarray(MED['z_top']) < SOXY_ZM])) * VPCFL_MARGIN
    elif SOXY_ZM is not None and MED_KIND == 'functions':    # fastest vp anywhere in the wide rows (rock beside the silt counts)
        _mw = probe_medium((origin[0] - h, origin[0] + extent[0] + h), (origin[1] - h, origin[1] + extent[1] + h), SOXY_ZM - 1e-6 * h)[0]
        _vw = float(np.max(vp_bound(_mw['vp'], _mw['Qp']))) * VPCFL_MARGIN
    _dt4, dt_max = dt_max, min(dt_max, h / (_vw * np.sqrt(2 * np.sum(np.abs(SOXY_C))**2 + np.sum(c_SO)**2)))
    if os.environ.get('FD_SO_XY_KEEPDT') == '1':
        assert CFL_SAFETY * _dt4 <= dt_max, f"FD_SO_XY_KEEPDT: SO4 step {CFL_SAFETY * _dt4:.4e} s > limit {dt_max:.4e} s"
        CFL_SAFETY = CFL_SAFETY * _dt4 / dt_max
    rprint(f"FD_SO_XY={SOXY}: 8-point x / y derivatives in {int(_wide.sum())} of {n_z} rows (vp <= {_vw:.0f} m/s there), CFL limit "
           f"{dt_max:.4e} s = {dt_max / _dt4:.4f} x SO4, cfl_safety {CFL_SAFETY:.4f}")
''')
rep('def fgrid(name, dims, arr):\n', '''if SOXY:                                                     # v27s: d/dx, d/dy as explicit shifts (halo of space_order 4 is 4 points)
    SOXY_F = [fz(f'so_c{m + 1}', SOXY_K[m]) for m in range(4)] if SOXY_ZM is not None else None
    def DW(f, d, at, c=None):
        """8-point staggered derivative of f along d (x | y) at `at` (d: node, else half node); c: fixed coefficients."""
        c = c if c is not None else [F[z] for F in SOXY_F] if SOXY_F else [float(v) for v in SOXY_C]
        o, b = (0 if at == d else 1), f.indexify()
        return sum(c[m] * (b.subs(d, d + m + o) - b.subs(d, d - m - 1 + o)) for m in range(4)) / d.spacing

def fgrid(name, dims, arr):
''')
rep("        deriv = getattr(src_f, f'd{dname}')(x0={d: x0}).evaluate\n",
    "        deriv = DW(src_f, d, x0) if SOXY and dname != 'z' else getattr(src_f, f'd{dname}')(x0={d: x0}).evaluate\n")
rep("    if SO4_COEF == 'taylor':\n        return getattr", "    if SOXY and d is not z:\n        return DW(f, d, at)\n    if SO4_COEF == 'taylor':\n        return getattr")
rep('vxf, vyf, vzf = vx.forward, vy.forward, vz.forward\n', '''vxf, vyf, vzf = vx.forward, vy.forward, vz.forward
if SOXY:                                                     # v27s: momentum equation with the same x / y operators as the strain rates
    eq_v = [Eq(vx.forward, vx + dt * mat(MAT['b_vx']) * (DW(sxx, x, HX) + DW(sxy, y, y) + _dzb(sxz, 'n'))),
            Eq(vy.forward, vy + dt * mat(MAT['b_vy']) * (DW(sxy, x, x) + DW(syy, y, HY) + _dzb(syz, 'n'))),
            Eq(vz.forward, vz + dt * mat(MAT['b_vz']) * (DW(sxz, x, x) + DW(syz, y, y) + _dzb(szz, 'h')))]
''')
rep('                for o, cs in ((-1, SO4C[1]), (0, -SO4C[0]), (1, SO4C[0]), (2, -SO4C[1])):\n', '''                for o, cs in (((-1, SO4C[1]), (0, -SO4C[0]), (1, SO4C[0]), (2, -SO4C[1])) if not SOXY else
                              [(q_, c_) for m_, w_ in enumerate(SOXY_K[:, k_surf]) for q_, c_ in ((m_ + 1, w_), (-m_, -w_))]):
''')
rep("    SLOPE_TERMS = [('vx', D(vzf, x, HX), None), ('vy', D(vzf, y, HY), None)]\n", '''    SLOPE_TERMS = [('vx', D(vzf, x, HX), None), ('vy', D(vzf, y, HY), None)] if not SOXY else [   # v27s: coefficients of the surface row
        (c_, DW(vzf, d_, a_, [float(v) for v in SOXY_K[:, k_surf]]), None) for c_, d_, a_ in (('vx', x, HX), ('vy', y, HY))]
''')
open(sys.argv[2], 'w').write(s)
