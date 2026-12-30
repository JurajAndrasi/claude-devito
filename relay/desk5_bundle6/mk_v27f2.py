"""python mk_v27f2.py f1.py FULL_MPI_v27f.py    H5, part 2 of 2 (after mk_v27f1.py): surface rows, CPML part of the coupled rows, surface forces and receivers."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
rep("assert not SYM8, 'mk_v27f2.py not applied'\n", '')
rep('    fac = _mzn if kind == \'n\' else _mzh\n', "    if SYM8:\n        return Z8(f, 'e' + kind)\n    fac = _mzn if kind == 'n' else _mzh\n")
rep("        if dname == 'z':                                     # L2 metric", "        if SYM8 and dname == 'z':\n            deriv = Z8(src_f, ('m' if name[4] == 's' else 'e') + loc)\n        elif dname == 'z':                                     # L2 metric")
rep('                corrections.append(Eq(tgt, tgt + coeff*psi, subdomain=sd))\n', '''                corrections.append(Eq(tgt, tgt + coeff*psi, subdomain=sd))
                if SYM8 and name in ('psi_vz_dx', 'psi_vz_dy', 'psi_sxz_dx', 'psi_syz_dy'):   # v27f: the Q rows also get the CPML part
                    for m_ in range(4):
                        ks_, kt_ = (m_, 1) if name[4] == 'v' else (1, m_); d_ = (FS_Q[m_] - (m_ == 1)) * psi.indexify().subs(z, ks_)
                        corrections.append(Eq(tgt.subs(z, kt_), tgt.subs(z, kt_) + coeff.subs(z, kt_) * d_, subdomain=sd))
                        if comp is not None and target is targets[0][0] and not ELASTIC:
                            for e_ in psi_feed_eqs(comp, d_, sd):   # through the common function (also right with FD_PSI_FP16)
                                feeds.append(Eq(e_.lhs.subs(z, 1), e_.rhs.subs(z, 1), subdomain=sd, implicit_dims=(grid.time_dim,)))
''')
rep("    eq_fs_v0 = [Eq(f[t+1, x, y, k_dead], 0) for f in (vx, vy)]  # after vel_corr: dead node layer\n", '''    if SYM8:                                                 # v27f: increments on the interior update
        _inc = lambda v_, k_, e_: Eq(v_[t+1, x, y, k_], v_[t+1, x, y, k_] + dt * matp(MAT['b_' + v_.name], k_) * e_)
        eq_fs_v = [_inc(vz, m_, (FS_Q[m_] - (m_ == 1)) * (Dh(sxz, x, x, 1) + Dh(syz, y, y, 1))) for m_ in range(4)]
        eq_fs_v += [_inc(v_, k_, c_ * s_[t, x, y, j_] / h) for a_, k_, j_, c_ in FS_EXTRA for v_, s_ in ([(vz, szz)] if a_ == 'h' else [(vx, sxz), (vy, syz)])]
    eq_fs_v0 = [Eq(f[t+1, x, y, k_dead], 0) for f in (vx, vy)]  # after vel_corr: dead node layer
''')
rep('    # ---------- Anelastic functions on the planes: after psi_ane_upd, before interior sigma ----------\n', '''    if SYM8:
        rates_n1['zz'] = sum(float(FS_Z[1, j_]) * vz[t+1, x, y, j_] for j_ in range(7)) / h
        for cp_, v_, d_, H_ in (('xz', vx, x, HX), ('yz', vy, y, HY)):
            rates_h1[cp_] = sum(float(FS_X[1, j_]) * v_[t+1, x, y, j_] for j_ in range(1, 8)) / h + sum(FS_Q[m_] * Dh(vzf, d_, H_, m_) for m_ in range(4))
    # ---------- Anelastic functions on the planes: after psi_ane_upd, before interior sigma ----------
''')
rep("             'vy': ((0, 11.0 / 12.0), (1, -1.0 / 24.0))}\n", '''             'vy': ((0, 11.0 / 12.0), (1, -1.0 / 24.0))}
if SYM8:                                                     # v27f: transpose of the surface readout (weights in the buoyancy)
    SURF_ROWS = {'vz': tuple(enumerate(FS_RZ)), 'vx': tuple(enumerate(FS_RX[:2])), 'vy': tuple(enumerate(FS_RX[:2]))}
''')
rep("                    for dk, fz_ in SURF_ROWS['vz']: ", "                    for dk, fz_ in ((0, FS_RX[2] / 0.375),) if SYM8 else SURF_ROWS['vz']: ")
rep("SURF_SLOPE    = FREE_SURFACE == 'wafda' and (SURF_REC", "SURF_SLOPE    = FREE_SURFACE == 'wafda' and (SYM8 or SURF_REC")
rep("SLOPE_C = 3.0 * h / 8.0\n", "SLOPE_C = 3.0 * h / 8.0\nif SYM8:\n    QUAD_W, SLOPE_C = np.array(FS_RX[:2]), FS_RX[2] * h\n")
rep("        if on_plane:\n            return k_surf, np.array([1.0])\n", "        if on_plane:\n            return k_surf, np.array(FS_RZ if SYM8 else [1.0])\n")
rep("        out.append((np.array([F_KMIN['vz']]), np.array([1.0])))\n", "        out.append((F_KMIN['vz'] + np.arange(3), np.array(FS_RZ)) if SYM8 else (np.array([F_KMIN['vz']]), np.array([1.0])))\n")
open(sys.argv[2], 'w').write(s)
