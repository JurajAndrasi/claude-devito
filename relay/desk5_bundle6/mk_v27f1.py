"""python mk_v27f1.py FULL_MPI_v27j.py f1.py; python mk_v27f2.py f1.py FULL_MPI_v27f.py    H5, part 1 of 2: FD_FS=sym8 with FD_SO_Z=8 (both or none): desk 1's symmetric free surface (cl_band.json
e9b3c94e, band form) and SO8 minimax z derivatives (fine role or normal run; the coarse role is unchanged). Row weights sit in the moduli and densities of
the top 4 rows; the momentum rows are the exact negative transpose of the strain rows. FD_SO_Z_BLEND=<rows> (12): SO8 -> SO4 above the DG interface.
Unset = v27j. Also applies on top of mk_v27m / mk_v27s / mk_v27q / mk_v27w / mk_v27r / mk_v27x."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
rep('# FULL_MPI_v27j.py = v27i + FD_DG_ZST', '# FULL_MPI_v27f.py: + FD_FS=sym8 / FD_SO_Z=8 (symmetric free surface, SO8 z; unset = v27j)\n# FULL_MPI_v27j.py = v27i + FD_DG_ZST')
rep('if TAU_EPS > 0:                                              # Rayleigh damping: dt^2', '''assert (os.environ.get('FD_FS'), os.environ.get('FD_SO_Z')) in ((None, None), ('sym8', '8')), "FD_FS=sym8 and FD_SO_Z=8 go together"
SYM8 = os.environ.get('FD_FS') == 'sym8' and DG_ROLE != 'coarse'   # v27f (H5)
FS_C8 = (1.216774, -0.093006, 0.014743, -0.001645)
assert not SYM8, 'mk_v27f2.py not applied'
FS_GZ = [[-1.288796760367, 1.162030839079, 0.1018587272097, 0.04078866911053, -0.0346631190391, 0.01878164400668, 0],
         [0.2346991279549, -1.262135637993, 1.077221771973, -0.04717111316868, 0.001648481035277, -0.004262629801091, 0],
         [-0.08322687628181, 0.1451191924579, -1.206145260144, 1.227121399408, -0.09679642508525, 0.0155729696445, -0.001645]]
FS_GX = [[-1.034867462585, 1.120848538318, -0.110150631927, 0.01729643313159, 0.007311519534926, -0.0004383964722324, 0],
         [0.059689532615, -1.179491369551, 1.209264261931, -0.1002571464278, 0.01385667964522, -0.003061958212375, 0],
         [-0.01892136145454, 0.0971280954294, -1.216352964242, 1.216875089483, -0.09205037329739, 0.01496651408143, -0.001645]]
FS_Q = [0.07623955315968, 0.9917452608168, -0.1039036615077, 0.03591884753126]
FS_W = [[1.029330641729, 0.9670596475094, 1.006551679674, 1.002200688878],
        [0, 1.238585768927, 1.01876493346, 0.9905810475768],
        [1.023898823365, 0.9728641347211, 1.00844478088, 1.001109661164],
        [0.4400460621966, 1.084723107202, 0.9848658824955, 0.9965395439286]]
FS_RZ, FS_RX = [1.10001974506, -0.001023927379535, -0.09898713553492], [1.17403151092, -0.1740484178151, 0.2787154122141]
if SYM8:
    assert FREE_SURFACE == 'wafda' and SO4_COEF == 'taylor' and not MIRROR and not OOC_LT and PLANE_WAVE is None and NPROCS == 1 and MED_KIND != 'fdmod' \\
        and not LEGACY and TAU_EPS == 0 and os.environ.get('FD_SINGLE_BUF') != '1' and os.environ.get('FD_SO_XY_KEEPDT') != '1' \\
        and os.environ.get('FD_CUSTOM_KERNEL', '0') == '0' and (ZST is None or ZST_KU >= 8), "FD_FS=sym8: see the list of refused options in the builder"
    _sxy = np.sum(np.abs(SOXY_C)) if globals().get('SOXY') else np.sum(c_SO); _old = dt_max
    dt_max = min(dt_max, h / (vp_cfl * np.sqrt(2 * _sxy**2 + np.sum(np.abs(FS_C8))**2)))
    rprint(f"FD_FS=sym8, FD_SO_Z=8: CFL limit {dt_max:.4e} s = {dt_max / _old:.4f} x before, {dt_max * vp_cfl * np.sqrt(3) * 7 / 6 / h:.4f} x SO4 in x, y, z")
''' + 'if TAU_EPS > 0:                                              # Rayleigh damping: dt^2')
rep("if VAR == 'z':                                               # vx and vy share the node-z buoyancy\n", '''if SYM8:                                                     # v27f: row weights -> moduli (wn, wh) and densities (wx, wz)
    _wv = {k_: np.r_[p_, FS_W[i_], np.ones(8)] for k_, i_, p_ in (('n', 0, [1.0]), ('h', 1, []), ('x', 2, [1.0]), ('z', 3, []))}; _wv['h'][0] = 1.0
    for A_, L_ in ((U, {nm: _wv[PARAMS[nm][1]] for nm in PARAMS}), (RHO, {c: _wv['z' if c == 'vz' else 'x'] for c in RHO})):
        for nm in L_:
            A_[nm] = A_[nm] if VAR == 'xyz' else np.array(A_[nm]); A_[nm][..., :8] *= L_[nm][:8]
if VAR == 'z':                                               # vx and vy share the node-z buoyancy
''')
rep('def _dzb(f, at):\n', '''if SYM8:                                                     # v27f: dense strain rows -> z tables; momentum rows = -transpose
    def _std(n, c, half):
        """row k: node k <- half rows k + m, k - 1 - m; half k <- node rows k + 1 + m, k - m."""
        M = np.zeros((n, n))
        for k_ in range(n):
            for m_, c_ in enumerate(c):
                for j_, v_ in ((k_ + m_ + half, c_), (k_ - 1 - m_ + half, -c_)):
                    if 0 <= j_ < n: M[k_, j_] += v_
        return M
    _S8, _S4, _S2 = ([_std(n_z, c_, q_) for q_ in (0, 1)] for c_ in (FS_C8, (9 / 8, -1 / 24), (1.0,)))
    _nb = 0
    if DG_ROLE == 'fine':                                    # SO8 -> SO4 over _nb rows, ending at row _ke; from _ke + 4 on the rows of v27j
        _ke = DG_KI - 6; _nb = min(int(os.environ.get('FD_SO_Z_BLEND', '12')), _ke - 5)
        assert _nb >= 6, f"FD_SO_Z=8: only {n_z} fine rows, no room for the transition to the dgrid interface"
    _b = np.clip((np.arange(n_z) - _ke) / _nb + 1, 0, 1)[:, None] if _nb else 0.0
    FS_Z, FS_X = [(1 - _b) * _S8[q_] + _b * _S4[q_] for q_ in (0, 1)]                  # dvz -> node rows, dvx / dvy -> half rows
    FS_Z[0] = 0; FS_X[0] = 0; FS_X[:, 0] = 0
    FS_Z[1:4, :7] = FS_GZ; FS_X[1:4, 1:8] = FS_GX; FS_X[1:4, 8:] = 0; FS_Z[1:4, 7:] = 0
    _T = [-FS_X.T, -FS_Z.T]                                  # txz -> node rows (vx, vy), tzz -> half rows (vz)
    if _nb:
        for q_, k2_ in ((0, DG_KI), (1, DG_KI - 1)):
            for M_ in ((FS_Z, FS_X)[q_], _T[q_]):
                M_[_ke + 4:] = _S4[q_][_ke + 4:]; M_[k2_:] = _S2[q_][k2_:]
    FS_TAB, FS_EXTRA = {}, []
    for key_, M_, q0_ in (('en', FS_Z, -4), ('eh', FS_X, -3), ('mn', _T[0], -4), ('mh', _T[1], -3)):
        FS_TAB[key_] = [(q_, fz(f'z8_{key_}{q_ - q0_}', [M_[k_, k_ + q_] if 0 <= k_ + q_ < n_z else 0.0 for k_ in range(n_z)])) for q_ in range(q0_, q0_ + 8)]
        _o = [(k_, j_, M_[k_, j_]) for k_, j_ in zip(*np.nonzero(M_)) if not q0_ <= j_ - k_ < q0_ + 8]
        assert all(k_ == 1 for k_, _, _ in _o) if key_[0] == 'e' else True
        FS_EXTRA += [(key_[1], int(k_), int(j_), float(v_)) for k_, j_, v_ in _o if key_[0] == 'm']
    rprint(f"FD_FS=sym8: {n_z} rows, transition over {_nb} rows, {len(FS_EXTRA)} momentum entries outside 8 points {FS_EXTRA}")
    def Z8(f, key):
        b_ = f.indexify()
        return sum(F_[z] * b_.subs(z, z + q_) for q_, F_ in FS_TAB[key]) / z.spacing * (_mzn if key[1] == 'n' else _mzh)
def _dzb(f, at):
    if SYM8:
        return Z8(f, 'm' + at)
    return _dzb0(f, at)
def _dzb0(f, at):
''')
open(sys.argv[2], 'w').write(s)
