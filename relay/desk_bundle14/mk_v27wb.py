"""python mk_v27wb.py FULL_MPI_v27stage1yb.py FULL_MPI_v27stage1ybwb.py    D14 (desk 1): FD_X_BLOCKS=<iim_wall_recip.json> = interface blocks for the vertical silt / rock wall; after mk_v27b.py.
Needs FD_SO_Z_BLOCKS (base depth and wall position x0 from FD_SO_Z_BLOCKS_AT); rock x < x0, silt x > x0, x0 on a node column. Same form as mk_v27b.py, turned by 90 degrees: at the end of each
half step the increments of 4 node columns (x0 - h .. x0 + 2 h) / 3 half columns (x0 -+ h/2, x0 + 3h/2) are mixed, in the silt rows above the base blocks: s_j += sum_k (T_jk - delta_jk) ds_k,
T = C_block / own moduli. The base blocks then start at x0 + 2.6 h. CPML, memory variables and the surface weights are included that way. Unset = bitwise."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep("(xc_of[q_] > _x0 + 0.6 * h).astype(float)", "(xc_of[q_] > _x0 + (2.6 if os.environ.get('FD_X_BLOCKS') else 0.6) * h).astype(float)")
rep("CPML_GROUP = os.environ.get('FD_CPML_GROUP', '0') == '1' and", '''if os.environ.get('FD_X_BLOCKS') and DG_ROLE != 'coarse':       # v27wb (D14)
    assert '_mix' in globals() and not globals().get('ROCKF'), "FD_X_BLOCKS: needs FD_SO_Z_BLOCKS; not tested with FD_ROCKF"
    def _wall():
        w_ = json.load(open(os.environ['FD_X_BLOCKS'])); ha, so = w_['hard'], w_['soft']; bl = {q_: np.array(w_['blocks'][q_][0]) * w_['scale'][q_] for q_ in ('Bx', 'Bz', 'Cz', 'Cs', 'X', 'L', 'Y')}
        ic = int(np.argmin(np.abs(np.asarray(xc_of['n']) - _x0))); kr = _k0 - 2                                    # kr: a silt row without surface weights
        assert abs(xc_of['n'][ic] - _x0) < 1e-6 * h and abs(xc_of['h'][ic] - _x0 - h / 2) < 1e-6 * h and kr >= 5, "FD_X_BLOCKS: wall on a node column"
        jn, jh = ic + np.arange(-1, 3), ic + np.arange(-1, 2); own = lambda a_, i_: np.asarray(a_, dtype=float)[i_, kr]; mu = lambda m_: m_['rho'] * m_['vs']**2; pp = lambda m_: m_['rho'] * m_['vp']**2
        def sc(a_, i_, f_):                                  # model value / value of the json per column, interface column: geometric mean of its neighbours
            o_ = own(a_, i_); d_ = o_ / np.array([f_(ha)] + ([1.0] if len(i_) == 4 else []) + [f_(so)] * 2)
            if len(i_) == 4: d_[1] = np.sqrt(d_[0] * d_[2])
            assert np.all(np.abs(d_ - 1) < 0.2), f"FD_X_BLOCKS: the model at the wall does not fit the json {d_}"; return d_, o_
        sq = lambda d_: np.sqrt(np.outer(d_, d_)); R_ = lambda m_: m_['rho']
        (dx, ox), (dv, ov) = sc(RHO['vx'], jh, R_), sc(RHO['vy'], jn, R_); (dh, oh), (dy, oy), (dp, op) = sc(U['mu_xy'], jh, mu), sc(U['mu_yz'], jn, mu), sc(U['Pi_z'], jn, pp)
        Tvx, Tvn, Tsh, Tyz = bl['Bz'] / sq(dx) * ox, bl['Bx'] / sq(dv) * ov, bl['Cs'] * sq(dh) / oh, bl['Y'] * sq(dy) / oy
        CL = bl['Cz'] @ bl['L']; A_ = bl['L'].T @ CL; X_, Y_ = bl['X'], bl['Y']; C_ = np.block([[A_ + X_, A_ + X_ - 2 * Y_, CL.T], [A_ + X_ - 2 * Y_, A_ + X_, CL.T], [CL, CL, bl['Cz']]])   # yy, zz, xx
        P_ = np.zeros((12, 12)); la = own(U['lam_zx'], jn)
        for i_ in range(4): P_[np.ix_([i_, i_ + 4, i_ + 8], [i_, i_ + 4, i_ + 8])] = la[i_] + (op[i_] - la[i_]) * np.eye(3)
        Tn = (C_ * sq(np.tile(dp, 3))) @ np.linalg.inv(P_)
        k_ = np.arange(n_z); mz = {'n': fgrid('wbl_mn', (z,), ((k_ >= 1) & (k_ <= kr)).astype(float)), 'h': fgrid('wbl_mh', (z,), (k_ <= kr).astype(float))}
        def mix(names, cols, T, q_):
            ds = tuple(w for w in grid.dimensions if w in (y, z)); at = [(FIELDS[f_], int(i_)) for f_ in names for i_ in cols]; D_ = T - np.eye(len(at))
            d_ = [Function(name=f'wbl_{f_}{i_}', grid=grid, dimensions=ds, shape=tuple(n_y if w == y else n_z for w in ds), space_order=0, dtype=np.float32) for f_ in names for i_ in range(len(cols))]
            return ([Eq(g_[ds], f_[t+1, i_, y, z] - f_[t, i_, y, z]) for g_, (f_, i_) in zip(d_, at)],
                    [Eq(f_[t+1, i_, y, z], f_[t+1, i_, y, z] + mz[q_][z] * sum(float(D_[a_, b_]) * g_[ds] for b_, g_ in enumerate(d_) if abs(D_[a_, b_]) > 1e-9)) for a_, (f_, i_) in enumerate(at)])
        rprint(f"FD_X_BLOCKS: wall x = {_x0:g} m (column {ic}), rows 1..{kr}; density x {np.round(dv, 3)}, moduli x {np.round(dp, 3)} / {np.round(dy, 3)}")
        return (_cat(mix(['vx'], jh, Tvx, 'n'), mix(['vy'], jn, Tvn, 'n'), mix(['vz'], jn, Tvn, 'h')),
                _cat(mix(['syy', 'szz', 'sxx'], jn, Tn, 'n'), mix(['sxy'], jh, Tsh, 'n'), mix(['sxz'], jh, Tsh, 'h'), mix(['syz'], jn, Tyz, 'h')))
    _wv0, _ws0 = _wall(); eq_fs_v0, eq_fs_s0 = eq_fs_v0 + _wv0, eq_fs_s0 + _ws0
CPML_GROUP = os.environ.get('FD_CPML_GROUP', '0') == '1' and''')
open(sys.argv[2], 'w').write(s)
