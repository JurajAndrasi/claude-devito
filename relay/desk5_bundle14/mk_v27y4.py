# mk_v27y4.py (desk 5, H14 part 4 of 4, after mk_v27y3.py): coarse-grained Q without a y pattern (always with FD_KY; FD_Q_XZ=1 alone: the same rule in 3D).
#   x-z checkerboard (2 mechanisms) or x-z 2 x 2 pattern (4); FD_Q_FULL=1 (2 mechanisms, not in the coarse role): both mechanisms in every point.  Unset = bitwise.
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep("CG_THETA = float(os.environ.get('FD_Q_THETA')", """QXZ = bool(os.environ.get('FD_KY')) or os.environ.get('FD_Q_XZ') == '1'           # v27y: no y pattern
QFULL = os.environ.get('FD_Q_FULL') == '1' and os.environ.get('FD_DG_ROLE') != 'coarse'   # v27y: second mechanism stored too (psi_*2)
assert not QFULL or (CB2 and QXZ and FREE_SURFACE == 'wafda'), "FD_Q_FULL=1 needs FD_Q_CB2=1 and FD_KY (or FD_Q_XZ=1)"
CG_THETA = 0.0 if QFULL else float(os.environ.get('FD_Q_THETA')""")
rep("    # Mechanism at (i, j, k): l = (c + 2a) XOR 3b", """    if QFULL:                                                # v27y: the other mechanism of the pattern, same point
        PSI.update({cp + '2': Function(name=f'psi_{cp}2', grid=grid, space_order=PSI_SO, dtype=np.uint16 if PSI16 else np.float32, **LZ) for cp in ZCOMP})
    # Mechanism at (i, j, k): l = (c + 2a) XOR 3b""")
rep("    jy = (np.arange(n_y) + CG_PY) % 2 ", """    if QFULL:
        AW2, BW2 = [{b: fgrid(f'{q_}w2{b}', (x, z), v_[L_ROLE[('x', b)]]) for b in (0, 1)} for q_, v_ in (('a', a_l), ('b', b_l))]
    jy = (np.arange(n_y) + CG_PY) % 2 """)
rep("    def ysel(F):\n", "    def ysel(F):\n        if QXZ: return F[0][x, z]                            # v27y\n")
rep("    if CG_THETA == 1.0:                                      # local rule: own", """    if QXZ:                                                  # v27y
        assert VAR != 'xyz', "FD_Q_XZ: y-invariant medium only"
        if QFULL:
            return QM_ * (K('own') * P[x, y, z] + K('x') * PsiRead(PSI[cp + '2'])[x, y, z])
        _w = {(0, -1): wxm[x], (0, 1): wxp[x], (1, -1): wzm[z], (1, 1): wzp[z]}
        nx_, nz_ = sum(_w[0, q] * P[x + q, y, z] for q in (-1, 1)), sum(_w[1, q] * P[x, y, z + q] for q in (-1, 1))
        nb_ = K('own') * P[x, y, z] + (K('x') * (nx_ + nz_) / 2 if CB2 else K('x') * nx_ + K('z') * nz_
              + K('y') * sum(_w[0, q] * _w[1, r] * P[x + q, y, z + r] for q in (-1, 1) for r in (-1, 1)))
        return QM_ * (nb_ if CG_THETA == 0.0 else CG_THETA * N_REL * K('own') * P[x, y, z] + (1 - CG_THETA) * nb_)
    if CG_THETA == 1.0:                                      # local rule: own""")
rep("def psi_update_eqs(cp, rate, k=None):\n", """def psi_update_eqs(cp, rate, k=None):
    return psi_upd1(cp, rate, k, AW, BW) + (psi_upd1(cp + '2', rate, k, AW2, BW2) if QFULL else []) if not ELASTIC else []

def psi_upd1(cp, rate, k, AW, BW):
""")
rep("        m = ZMASK[K_MIN[cp]][z]\n        return [Eq(lhs, psi_write(", "        m = ZMASK[K_MIN[cp[:2]]][z]\n        return [Eq(lhs, psi_write(")
rep("    return [Eq(lhs, psi_write(PsiRead(PSI[cp])[x, y, z] + ysel(BW) * delta), subdomain=sd, implicit_dims=(grid.time_dim,))]\n",
"""    return [Eq(PSI[c_][x, y, z], psi_write(PsiRead(PSI[c_])[x, y, z] + ysel(b_) * delta), subdomain=sd, implicit_dims=(grid.time_dim,))
            for c_, b_ in ([(cp, BW), (cp + '2', BW2)] if QFULL else [(cp, BW)])]
""")
rep("if not ELASTIC and CG_THETA == 0.0:\n", "if QXZ and not ELASTIC:\n    CG_RULE = ', both mechanisms in every point' if QFULL else CG_RULE + ', x-z pattern'\nif not ELASTIC and CG_THETA == 0.0 and not QFULL:\n")
open(sys.argv[2], 'w').write(s)
