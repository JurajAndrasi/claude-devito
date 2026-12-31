"""python mk_coarse.py FULL_MPI_v27stage1yb.py FULL_MPI_v27c.py      (E15; needs mk_v27m.py and mk_fp16.py in the chain)
FD_COARSE_XCONTIG=1: coarse dgrid role stored as [y][z][x]; FD_COARSE_PSI_FP16=1: its 6 anelastic psi in 16 bit (FD_COARSE_PSI_EXP=<k>: scale 2^k).
Independent of the fine-role switches. Unset = unchanged operators. FD_COARSE_XCONTIG needs the driver change of mk_dgrid_c.py."""
import sys
s = open(sys.argv[1]).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)


rep("XC = os.environ.get('FD_FINE_XCONTIG', '0') == '1' and DG_ROLE != 'coarse' ",
    "XC_ENV = 'FD_COARSE_XCONTIG' if DG_ROLE == 'coarse' else 'FD_FINE_XCONTIG'      # E15\nXC = os.environ.get(XC_ENV, '0') == '1' ")
rep("(('no dgrid role (fine role only)', DG_ROLE != 'fine')", "(('no dgrid role', not DG_ROLE)")
rep('rprint("FD_FINE_XCONTIG: memory order', 'rprint(XC_ENV + ": memory order')
rep("PSI16 = os.environ.get('FD_PSI_FP16', '0') == '1' and DG_ROLE != 'coarse' and not ELASTIC\n",
    "PSI16_ENV = 'FD_COARSE_PSI_FP16' if DG_ROLE == 'coarse' else 'FD_PSI_FP16'\nPSI16 = os.environ.get(PSI16_ENV, '0') == '1' and not ELASTIC\n")
rep("(('no fine dgrid role', DG_ROLE != 'fine')", "(('no dgrid role', not DG_ROLE)")
rep("    PSI_EXP = int(os.environ.get('FD_PSI_EXP') or np.floor(12 - np.log2(_e0)))", """    if DG_ROLE == 'coarse':                                  # E15: r = source to top row; the test stayed 20 x below this estimate
        _r = [max(h, float(oz) - abs(float(s_.get('z', 0.0)))) for s_ in SOURCES]
        _e0 = max(np.max(np.abs(np.diff(M_))) / dt / (r_ * h) / (1 if s_['type'] == 'force' else r_) for M_, s_, r_ in zip(SRC_MN, SOURCES, _r)) / float(np.min(U['mu_xz']))
    PSI_EXP = int(os.environ.get('FD_COARSE_PSI_EXP' if DG_ROLE == 'coarse' else 'FD_PSI_EXP') or np.floor(12 - np.log2(_e0)))""")
rep('rprint(f"FD_PSI_FP16: psi x', 'rprint(f"{PSI16_ENV}: psi x')
rep("print('FD_PSI_FP16: largest stored", "print(PSI16_ENV + ': largest stored")
open(sys.argv[2], 'w').write(s)
