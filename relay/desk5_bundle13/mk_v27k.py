"""mk_v27k.py IN OUT (H13): FD_SO_XY_SILT=1: 8-point x / y derivatives only in the silt block (FD_SO_Z_BLOCKS_AT=<z,x0>, default 25,0), SO4 in the rock.
Weights c4 + M (c8 - c4), M = 0 | 1 at the STRESS / STRAIN point; the momentum equation uses the exact negative transpose. Unset = bitwise."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
rep("# FULL_MPI_v27b.py: +", "# FULL_MPI_v27k.py: + FD_SO_XY_SILT (8-point x / y only in the silt block; unset = v27j)\n# FULL_MPI_v27b.py: +")
rep("    _wide = np.ones(n_z, bool) if SOXY_ZM is None else _zn < SOXY_ZM\n", '''    _wide = np.ones(n_z, bool) if SOXY_ZM is None else _zn < SOXY_ZM
    SILT = os.environ.get('FD_SO_XY_SILT') == '1'            # v27k (H13)
    SILT_Z, SILT_X = (float(q_) for q_ in os.environ.get('FD_SO_Z_BLOCKS_AT', '25,0').split(','))
    assert not SILT or (SOXY_ZM is None and VAR == 'xz' and DG_ROLE != 'coarse'), "FD_SO_XY_SILT: x-z medium, fine role, without FD_SO_XY_ZMAX"
''')
rep("    _dt4, dt_max = dt_max, min(dt_max, h / (_vw", "    if SILT:                                                 # the rock keeps SO4 in x, y; the silt (vp 500) allows a much larger step\n"
    "        _vw = vp_cfl * np.sum(c_SO) / np.sum(np.abs(SOXY_C))\n    _dt4, dt_max = dt_max, min(dt_max, h / (_vw")
rep("    _sxy = np.sum(np.abs(SOXY_C)) if globals().get('SOXY') else np.sum(c_SO); _old", "    _sxy = np.sum(np.abs(SOXY_C)) if globals().get('SOXY') and not SILT else np.sum(c_SO); _old")
rep('''        c = c if c is not None else [F[z] for F in SOXY_F]''', '''        if SILT:
            q_ = {'sxx': 'nn', 'syy': 'nn', 'szz': 'nn', 'sxy': 'hn', 'sxz': 'hh', 'syz': 'nh', 'vxx': 'nn', 'vyy': 'nn', 'vxy': 'hn',
                  'vyx': 'hn', 'vzx': 'hh', 'vzy': 'nh'}[f.name + (d.name if f.name[0] == 'v' else '')]
            o, b, M_ = (0 if at == d else 1), f.indexify(), SILT_M[q_][x, z]
            df = lambda e, w: sum(float(w[m]) * (e.subs(d, d + m + o) - e.subs(d, d - m - 1 + o)) for m in range(4)) / d.spacing
            c4, dc = np.array([9/8, -1/24, 0.0, 0.0]), SOXY_C - np.array([9/8, -1/24, 0.0, 0.0])
            return df(b, c4) + (M_ * df(b, dc) if f.name[0] == 'v' else df(M_ * b, dc))       # strain rate | its negative transpose
        c = c if c is not None else [F[z] for F in SOXY_F]''')
rep("    def DW(f, d, at, c=None):\n", '''    SILT_M = {}
    for q_ in ('nn', 'hn', 'hh', 'nh') if SILT else ():
        _mx = origin[0] + (np.arange(n_x) + 0.5 * (q_[0] == 'h')) * h > SILT_X + SILT_DX * h
        _mz = (ZOF(np.arange(n_z) + 0.5 * (q_[1] == 'h')) if ZST is not None else oz + (np.arange(n_z) + 0.5 * (q_[1] == 'h')) * h) < SILT_Z + 1e-6 * h
        _dm = tuple(d_ for d_ in grid.dimensions if d_ in (x, z)) if XC else (x, z)
        SILT_M[q_] = Function(name=f'silt_{q_}', grid=grid, dimensions=_dm, shape=tuple(n_x if d_ == x else n_z for d_ in _dm), space_order=4, dtype=np.float32)
        _a = np.outer(_mx, _mz).astype(np.float32); SILT_M[q_].data[:] = _a       # data: always (x, z)
    if SILT:
        rprint(f"FD_SO_XY_SILT: 8-point x / y derivatives at {float(np.mean(SILT_M['nn'].data)) * 100:.1f} % of the points (x > {SILT_X:g} m, z < {SILT_Z:g} m)")
    def DW(f, d, at, c=None):
''')
rep("for m_, w_ in enumerate(SOXY_K[:, k_surf]) for q_, c_", "for m_, w_ in enumerate(SOXY_K[:, k_surf] if not SILT or np.asarray(SILT_M['hh' if c == 'vx' else 'nh'].data)[ix_, k_surf] > 0 "
    "else (9/8, -1/24, 0.0, 0.0)) for q_, c_")
rep("(c_, DW(vzf, d_, a_, [float(v) for v in SOXY_K[:, k_surf]]), None)", "(c_, DW(vzf, d_, a_, None if SILT else [float(v) for v in SOXY_K[:, k_surf]]), None)")
s = s.replace("SILT_DX", "float(os.environ.get('FD_SILT_DX', '0'))")
open(sys.argv[2], 'w').write(s)
