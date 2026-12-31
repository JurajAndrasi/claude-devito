# mk_v27wbfix.py (desk 5, 31.12.): run AFTER desk 1's mk_v27wb.py 0d273cda.  FD_X_BLOCKS: the averaged column at the wall has orthorhombic moduli in the main code
# (Pi_x 0.907, Pi_y = Pi_z 4.193, lam_xy = lam_zx 0.535, lam_yz 1.617 GPa); the blocks were scaled with isotropic ones (Pi_z, lam_zx).  Unset FD_X_BLOCKS = bitwise.
import sys
s = open(sys.argv[1]).read()
a = """P_ = np.zeros((12, 12)); la = own(U['lam_zx'], jn)
        for i_ in range(4): P_[np.ix_([i_, i_ + 4, i_ + 8], [i_, i_ + 4, i_ + 8])] = la[i_] + (op[i_] - la[i_]) * np.eye(3)
"""
assert s.count(a) == 1, s.count(a)
s = s.replace(a, """P_ = np.zeros((12, 12)); g3 = [[own(U[q_], jn) for q_ in l_] for l_ in (('Pi_y', 'lam_yz', 'lam_xy'), ('lam_yz', 'Pi_z', 'lam_zx'), ('lam_xy', 'lam_zx', 'Pi_x'))]   # yy, zz, xx
        for i_ in range(4): P_[np.ix_([i_, i_ + 4, i_ + 8], [i_, i_ + 4, i_ + 8])] = [[c_[i_] for c_ in l_] for l_ in g3]
""")
open(sys.argv[2], 'w').write(s)
