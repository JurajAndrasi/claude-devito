"""python mk_v27q.py FULL_MPI_v27j.py FULL_MPI_v27q.py    H2: 2-mechanism checkerboard Q for the high-band run (desk 4, q_coarse_20hz.md section 6).
FD_Q_CB2=1: mechanism l = (i + j + k) mod 2, other one = mean of the 6 face neighbours; theta 0.85, f_l fitted to 6-24 Hz (FD_Q_FIT=lo,hi).
FD_Q_FREF=<Hz> (13 with CB2): moduli matched there to the case velocities (given at f_ref) carried along the Q law.
FD_Q_THETA=<theta>: cg_theta, also without CB2 (4 mechanisms). Unset = v27j. Also applies on top of mk_v27m.py / mk_v27s.py."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
rep('# FULL_MPI_v27j.py = v27i + FD_DG_ZST', '# FULL_MPI_v27q.py: + FD_Q_CB2 / FD_Q_THETA / FD_Q_FREF / FD_Q_FIT (2-mechanism checkerboard Q; unset = v27j)\n# FULL_MPI_v27j.py = v27i + FD_DG_ZST')
rep("HOR_MARGIN_FRAC, Z_MARGIN = C['margin_frac'], C['z_margin']\n", '''HOR_MARGIN_FRAC, Z_MARGIN = C['margin_frac'], C['z_margin']
CB2 = os.environ.get('FD_Q_CB2') == '1'                      # v27q (H2)
if CB2:
    assert C['medium'][0] != 'fdmod', "FD_Q_CB2: not with 'fdmod' (Y_l from the files)"
    N_REL, F_FIT = 2, tuple(float(v_) for v_ in os.environ.get('FD_Q_FIT', '6,24').split(','))
F_MATCH = float(os.environ.get('FD_Q_FREF') or (13.0 if CB2 else 0.0)) or None   # None: velocities matched at f_ref (v27j)
''')
rep("CG_THETA = float(C['cg_theta']) ", "CG_THETA = float(os.environ.get('FD_Q_THETA') or (0.85 if CB2 else C['cg_theta'])) ")
rep('w_ref = 2.0 * np.pi * F_REF\n', '''w_ref = 2.0 * np.pi * (F_MATCH or F_REF)
def c_match(v, Q):
    """v27q: case velocity v (phase velocity at f_ref) -> at F_MATCH along the Q law: ln c2 / c1 = 1 / pi int Q^-1 dln f."""
    if F_MATCH is None:
        return v
    u_, Q = np.linspace(np.log(F_REF), np.log(F_MATCH), 65), np.asarray(Q, dtype=float)
    qi = np.array([1.0 / (Q if Q_LAW is None else Q_LAW(Q, np.exp(q_))) for q_ in u_])
    return v * np.exp(np.sum(0.5 * (qi[1:] + qi[:-1]), axis=0) * (u_[1] - u_[0]) / np.pi)
if CB2 or F_MATCH:
    rprint(f"FD_Q (v27q): {N_REL} mechanisms{' (checkerboard)' if CB2 else ''}, theta {CG_THETA:g}, fit {F_FIT} Hz, velocities matched at "
           f"{F_MATCH or F_REF:g} Hz (given at {F_REF:g} Hz; factor Q 20: {float(c_match(1.0, 20.0)):.5f}, Q 100: {float(c_match(1.0, 100.0)):.5f})")
''')
rep('    Ymu, Ylp = Y_lookup(Qs, exact), Y_lookup(Qp, exact)\n', '    vp, vs = c_match(vp, Qp), c_match(vs, Qs)\n    Ymu, Ylp = Y_lookup(Qs, exact), Y_lookup(Qp, exact)\n')
rep('muU_M   = rho_M * vs_M**2 *', 'muU_M   = rho_M * c_match(vs_M, Qs_M)**2 *')
rep('lp2mU_M = rho_M * vp_M**2 * np.real(', 'lp2mU_M = rho_M * c_match(vp_M, Qp_M)**2 * np.real(')
rep('CG_THETA * (MT_np[nm] - 4 * rs(b_l)', 'CG_THETA * (MT_np[nm] - N_REL * rs(b_l)')
rep('    assert N_REL == 4, "coarse', '    assert N_REL == 4 or CB2, "coarse')
rep("    ROLE_XOR = {'own': 0, 'x': 2, 'y': 3, 'z': 1}\n", '''    ROLE_XOR = {'own': 0, 'x': 2, 'y': 3, 'z': 1}
    CG_A, CG_B = 2, 3
    if CB2:                                                  # v27q: l = a XOR b XOR c = (i + j + k) mod 2; 'x' = the other mechanism
        ROLE_XOR, CG_A, CG_B = {'own': 0, 'x': 1}, 1, 1
''')
rep('base = (np.arange(n_z)[None, :] % 2) + 2 * ((', 'base = (np.arange(n_z)[None, :] % 2) ^ CG_A * ((')
rep('(base ^ (3 * b)) ^ xr', '(base ^ (CG_B * b)) ^ xr')
rep('(((gk % 2) + 2 * ((gi + CG_PX) % 2)) ^ (3 * ((gj', '(((gk % 2) ^ CG_A * ((gi + CG_PX) % 2)) ^ (CG_B * ((gj')
rep('loc_ = mt - 4 * np.take', 'loc_ = mt - N_REL * np.take')
rep('CG_THETA * (mt - 4 * rs(b_l)', 'CG_THETA * (mt - N_REL * rs(b_l)')
rep("return QM_ * (4 * K('own')", "return QM_ * (N_REL * K('own')")
rep("    nb_sum = (K('own') * P[x, y, z]                          # v14 neighbour rule\n", '''    nb_sum = (K('own') * P[x, y, z] + K('x') * (             # v27q: other mechanism = mean of the 6 face neighbours
        wxm[x] * P[x - 1, y, z] + wxp[x] * P[x + 1, y, z] + wym[y] * P[x, y - 1, z] + wyp[y] * P[x, y + 1, z]
        + wzm[z] * P[x, y, z - 1] + wzp[z] * P[x, y, z + 1]) / 3) if CB2 else (
              K('own') * P[x, y, z]                          # v14 neighbour rule
''')
rep("CG_THETA * 4 * K('own')", "CG_THETA * N_REL * K('own')")
rep('loc = mat(MT[nm]) - 4 * Ko', 'loc = mat(MT[nm]) - N_REL * Ko')
rep('khat >= {6 * CG_THETA - 2:.2g})', 'khat >= {CG_THETA if CB2 else 6 * CG_THETA - 2:.2g})')
open(sys.argv[2], 'w').write(s)
