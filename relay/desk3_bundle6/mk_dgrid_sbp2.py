"""mk_dgrid_sbp2.py (desk 3, F6): python mk_dgrid_sbp2.py dgrid_run_sbp.py dgrid_run_sbp2.py      (after mk_dgrid_sbp.py; before or after desk 2's mk_dgrid_sep.py)
FD_DG_COUPLE=sbp WITHOUT FD_DG_ZST: energy-consistent coupling for the unstretched fine grid (fine dz = h at z_I), R 3 only. The SBP closure is imposed through the
ghost rows alone (fine half k_I, k_I + 1, fine node k_I + 1; coarse half 1, nodes 1, 2), so the main code's own SO4 stencil, CPML and Q run unchanged.
Ghost values are NOT physical (the fine copy of z_I too). Unset, or with FD_DG_ZST: unchanged operators."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
rep("assert os.environ.get('FD_DG_COUPLE', '') in ('', 'sbp')\n", "assert os.environ.get('FD_DG_COUPLE', '') in ('', 'sbp')\nSB2 = SBP and not os.environ.get('FD_DG_ZST')                       # F6\n")
rep("assert os.environ.get('FD_DG_ZST') and float(os.environ.get('FD_DG_SEL', '1')) == 0, 'FD_DG_COUPLE=sbp needs FD_DG_ZST and FD_DG_SEL=0'",
    "assert float(os.environ.get('FD_DG_SEL', '1')) == 0, 'FD_DG_COUPLE=sbp needs FD_DG_SEL=0'")
rep("OPT = ('advanced', {})\n", r'''if SB2:                                                             # F6: all exchange equations are rebuilt
    assert R == 3, 'unstretched sbp coupling: R 3 only'
    # (ghost row, weights of the last 3 fine rows, of the first 3 coarse rows): fine rows k_I-3..k_I-1 (half) / k_I-2..k_I (node), coarse rows 2..4 (half, 2 = z_I) / 3..5 (node)
    GHW = dict(h=[(KI, [-0.2288429431, 6.178759464, 7.546494291, -18.90223894, 6.40582813, 0]),
               (KI + 1, [-6.178759464, 167.1345515, 189.3116307, -517.9489078, 168.6814851, 0])], n=[(KI + 1, [-2.333333333, 25.76916745, -33.4870845, 11.05125039, 0, 0])]),\
          dict(h=[(1, [0, 0, 3.628590611, -2.932594436, 0.3984774467, -0.09447362154])], n=[(1, [0, 124.2795437, -179.6281681, 53.7158423, 2.738132768, -0.1053505966]),
               (2, [0, 5.233234157, -6.203530963, 1.868848083, 0.1053505966, -0.003901873946])])
    XE = Fn.get('XC_EQ', Eq)
    for L_ in (X_c2f, X_cpack, X_fpack, X_cunpack): L_['v'].clear(); L_['s'].clear()
    for nm in ('vx', 'vy', 'szz') + HALF_F:
        ph, t_ = ('v', 'h') if nm == 'vz' else ('v', 'n') if nm[0] == 'v' else ('s', 'n' if nm == 'szz' else 'h'); ox, oy = OXY[nm]; sx, sy = int(round(R * ox - ox)), int(round(R * oy - oy))
        kf0, kc0 = (KI - 3, 2) if t_ == 'h' else (KI - 2, 3); lv = ft + 1 if ph == 'v' else ft
        (ix0, wx), (iy0, wy) = iw(nfx, ncx, ox), iw(nfy, ncy, oy); I_ = []
        for d_, n_, q_ in ((fx, nfx, ix0), (fy, nfy, iy0)): I_.append(Function(name=f'g{d_.name}_{nm}', shape=(n_,), dimensions=(d_,), dtype=np.int32)); I_[-1].data[:] = q_
        WG = [[Function(name=f'g{c_}{a}_{nm}', shape=(n_,), dimensions=(d_,)) for a in range(4)] for c_, d_, n_ in (('u', fx, nfx), ('v', fy, nfy))]
        for a in range(4): WG[0][a].data[:] = wx[:, a]; WG[1][a].data[:] = wy[:, a]
        for g_, w in GHW[0][t_]:                                    # coarse rows -> plane -> fine ghost row (+ own fine rows)
            b = Function(name=f'bg_{nm}{g_ - KI}', shape=(ncx, ncy), dimensions=(xb, yb))
            X_cpack[ph].append(Eq(b[cx, cy], sum(w[3 + k] * CF[nm][ct + 1, cx, cy, kc0 + k] for k in range(3) if w[3 + k])))
            X_c2f[ph].append(XE(FF[nm][lv, fx, fy, g_], sum(w[k] * FF[nm][lv, fx, fy, kf0 + k] for k in range(3) if w[k])
                                + sum(WG[0][a][fx] * WG[1][c][fy] * b[I_[0][fx] + a, I_[1][fy] + c] for a in range(4) for c in range(4))))
        for g_, w in GHW[1][t_]:                                    # fine rows -> plane -> P^T / R^2 -> coarse ghost row (+ own coarse rows)
            pl = Function(name=f'pg_{nm}{g_}', shape=(nfx, nfy), dimensions=(fx, fy), space_order=4 * R); bf = Function(name=f'bh_{nm}{g_}', shape=(ncx, ncy), dimensions=(xq, yq))
            X_fpack[ph] += [XE(pl[fx, fy], sum(w[k] * FF[nm][ft + 1, fx, fy, kf0 + k] for k in range(3) if w[k])),
                            Eq(bf[xq, yq], sum(float(LZ[i + L2, j + L2]) * pl[R * xq + i + sx, R * yq + j + sy] for i in range(-L2, L2 + 1) for j in range(-L2, L2 + 1) if LZ[i + L2, j + L2] != 0))]
            X_cunpack[ph].append(Eq(CF[nm][ct + 1, cx, cy, g_], bf[cx, cy] + sum(w[3 + k] * CF[nm][ct + 1, cx, cy, kc0 + k] for k in range(3) if w[3 + k])))
OPT = ('advanced', {})
''')
open(sys.argv[2], 'w').write(s)
