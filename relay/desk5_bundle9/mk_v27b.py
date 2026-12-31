"""python mk_v27b.py FULL_MPI_v27stage1.py FULL_MPI_v27stage1b.py    H8 (after mk_v27f2.py, with or without mk_v27y.py): FD_SO_Z_BLOCKS=<json> = desk 1's
base blocks (iim_recip_so8z.json 47fe3505) for a flat silt base on a half row, with FD_FS=sym8. FD_SO_Z_BLOCKS_AT=<z,x0> (25,0): base depth, silt for x > x0.
All equations stay; at the end of each half step the increments of 4 node rows / 3 half rows are mixed in the silt columns: s_j += sum_k (T_jk - delta_jk) ds_k,
T_jk = C_jk / C_k (C = block, C_k = the row's own modulus), the same for v with the buoyancies. CPML and memory variables are included that way.
The blocks are scaled per row to the densities and moduli of the model. Unset = v27j."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('# FULL_MPI_v27f.py: +', '# FULL_MPI_v27b.py: + FD_SO_Z_BLOCKS (base blocks of desk 1; unset = v27j)\n# FULL_MPI_v27f.py: +')
rep("CPML_GROUP = os.environ.get('FD_CPML_GROUP', '0') == '1' and", '''if os.environ.get('FD_SO_Z_BLOCKS') and DG_ROLE != 'coarse':   # v27b (H8)
    import json
    assert SYM8 and VAR == 'xz', "FD_SO_Z_BLOCKS: needs FD_FS=sym8 and an x-z medium"
    _j = json.load(open(os.environ['FD_SO_Z_BLOCKS'])); _zb, _x0 = (float(q_) for q_ in os.environ.get('FD_SO_Z_BLOCKS_AT', '25,0').split(','))
    _k0 = int(round(_zb / h)); _kn, _kh = np.arange(_k0 + 2, _k0 - 2, -1), np.arange(_k0 + 1, _k0 - 2, -1)
    assert _j['n'] == 2 and abs(_zb - _k0 * h) < 1e-6 * h and _k0 >= 8 and (ZST is None or ZST_KU >= _k0 + 3), \\
        "FD_SO_Z_BLOCKS: base on a half row (z = k h), k >= 8, uniform h_z down to 3 rows below the base (z_uniform 30 at h 2.5)"
    _so, _ha = _j['soft'], _j['hard']; _ix = n_x - 1 - WS['x_hi'] - 2                 # a silt column
    _mu = lambda m_: m_['rho'] * m_['vs']**2
    _bl = {q_: np.array(_j['blocks'][q_][1]) * _j['scale'][q_] for q_ in ('Bx', 'Bz', 'Cz', 'Cs', 'X', 'L', 'Y')}
    _col = lambda a_, k_: np.asarray(a_, dtype=float)[_ix, k_]
    _rn, _rh = np.array([_ha['rho']] * 2 + [_so['rho']] * 2), np.array([_ha['rho'], 0, _so['rho']])
    _dn, _dh = _col(U['mu_xy'], _kn) / np.array([_mu(_ha)] * 2 + [_mu(_so)] * 2), _col(U['mu_xz'], _kh) / np.array([_mu(_ha), 1, _mu(_so)])
    _en, _eh = _col(RHO['vy'], _kn) / _rn, _col(RHO['vz'], _kh) / np.where(_rh > 0, _rh, 1)
    _dh[1], _eh[1] = np.sqrt(_dh[0] * _dh[2]), np.sqrt(_eh[0] * _eh[2])
    assert np.all(np.abs(np.r_[_dn / _en, _dh / _eh] - 1) < 0.2), f"FD_SO_Z_BLOCKS: velocities at the base do not fit the json {_dn / _en}"
    _sq = lambda d_: np.sqrt(np.outer(d_, d_))
    T_vx, T_vz = _bl['Bx'] / _sq(_en) * _col(RHO['vy'], _kn), _bl['Bz'] / _sq(_eh) * _col(RHO['vz'], _kh)
    T_xz, T_xy = _bl['Cs'] * _sq(_dh) / _col(U['mu_xz'], _kh), _bl['Y'] * _sq(_dn) / _col(U['mu_xy'], _kn)
    _dp = np.tile(_col(U['Pi_z'], _kn) / np.array([m_['rho'] * m_['vp']**2 for m_ in (_ha, _ha, _so, _so)]), 3)
    _CL = _bl['Cz'] @ _bl['L']; _A = _bl['L'].T @ _CL                                  # normal stresses (xx, yy, zz) x 4 rows
    _C = np.block([[_A + _bl['X'], _A + _bl['X'] - 2 * _bl['Y'], _CL.T], [_A + _bl['X'] - 2 * _bl['Y'], _A + _bl['X'], _CL.T], [_CL, _CL, _bl['Cz']]])
    _P = np.zeros((12, 12))
    for i_, m_ in enumerate((_ha, _ha, _so, _so)):
        _P[np.ix_([i_, i_ + 4, i_ + 8], [i_, i_ + 4, i_ + 8])] = m_['rho'] * (m_['vp']**2 - 2 * m_['vs']**2) + 2 * _mu(m_) * np.eye(3)
    T_n = (_C * np.sqrt(np.outer(_dp, 1 / _dp))) @ np.linalg.inv(_P)
    _mk = {q_: fgrid(f'blk_m{q_}', (x,), (xc_of[q_] > _x0 + 0.6 * h).astype(float)) for q_ in ('n', 'h')}
    def _mix(names, rows, T, mx):
        """temporaries d = increments of the rows, then the mixed update."""
        ds_ = tuple(q_ for q_ in grid.dimensions if q_ in (x, y))     # storage order of the grid
        d_ = [Function(name=f'blk_{f_}{k_}', grid=grid, dimensions=ds_, shape=tuple(n_x if q_ == x else n_y for q_ in ds_), space_order=0,
                       dtype=np.float32) for f_ in names for k_ in rows]
        at = [(FIELDS[f_], int(k_)) for f_ in names for k_ in rows]; D_ = T - np.eye(len(at))
        return ([Eq(q_[ds_], f_[t+1, x, y, k_] - f_[t, x, y, k_]) for q_, (f_, k_) in zip(d_, at)],
                [Eq(f_[t+1, x, y, k_], f_[t+1, x, y, k_] + _mk[mx][x] * sum(float(D_[a_, b_]) * q_[ds_] for b_, q_ in enumerate(d_) if abs(D_[a_, b_]) > 1e-9))
                 for a_, (f_, k_) in enumerate(at)])
    _cat = lambda *g_: [e_ for w_ in (0, 1) for q_ in g_ for e_ in q_[w_]]
    eq_fs_v0 = eq_fs_v0 + _cat(_mix(['vx'], _kn, T_vx, 'h'), _mix(['vy'], _kn, T_vx, 'n'), _mix(['vz'], _kh, T_vz, 'n'))
    eq_fs_s0 = eq_fs_s0 + _cat(_mix(['sxx', 'syy', 'szz'], _kn, T_n, 'n'), _mix(['sxy'], _kn, T_xy, 'h'), _mix(['sxz'], _kh, T_xz, 'h'), _mix(['syz'], _kh, T_xz, 'n'))
    rprint(f"FD_SO_Z_BLOCKS: base z = {_zb:g} m (half row {_k0}), silt for x > {_x0:g} m; scaled to the model: density x {np.round(_en, 3)}, moduli x {np.round(_dn, 3)}")
CPML_GROUP = os.environ.get('FD_CPML_GROUP', '0') == '1' and''')
open(sys.argv[2], 'w').write(s)
