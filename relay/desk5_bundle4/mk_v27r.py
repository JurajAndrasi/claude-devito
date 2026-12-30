"""python mk_v27r.py FULL_MPI_v27j.py FULL_MPI_v27r.py    H4 part 1: rotation / axial strain and point sources / receivers at 4 points per wavelength.
FD_ROT_ORDER=8 (or rot_strain=dict(order=8)): arms +-h .. +-4h with 8-point minimax weights (<= 0.14 % above 3.7 ppw), the same in recip_rot_sources
(there also for buried stations, as point forces instead of a moment tensor). FD_PT8=1: point forces, rec_adjoint and buried receivers use 8-point
minimax interpolation (<= 0.11 %) instead of trilinear (-29 % at 4 ppw half way between nodes) / Lagrange (-2.2 %). Unset = v27j."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('# FULL_MPI_v27j.py = v27i + FD_DG_ZST', '# FULL_MPI_v27r.py: + FD_ROT_ORDER / FD_PT8 (8-point rotation arms and point interpolation; unset = v27j)\n# FULL_MPI_v27j.py = v27i + FD_DG_ZST')
rep('def recip_rot_sources(x, y, z, comp, amp=1.0, n=None, d=1.0, **stf):\n', '''PT8, ROT_ORDER = os.environ.get('FD_PT8') == '1' and os.environ.get('FD_DG_ROLE') != 'coarse', int(os.environ.get('FD_ROT_ORDER', '4'))     # v27r (H4)
ROT_C = {4: (8 / 12, -1 / 12), 8: (0.8656976, -0.2752385, 0.0792833, -0.0134383)}   # d/dx f = sum c_m (f(+m d) - f(-m d)) / d; 8: minimax, 0 .. 3.7 ppw
_PT8_W = {}
def pt8_w(fr):
    """v27r: weights on the nodes -3 .. 4 for the value at fr in [0, 1): sum 1, smallest maximum error for all waves above 3.7 ppw."""
    fr = max(round(float(fr), 9), 0.0)
    if fr not in _PT8_W:
        j_, k_ = np.arange(-3, 5), np.linspace(0.02, 2 * np.pi / 3.7, 200); q_ = np.ones(k_.size)
        E_ = np.exp(1j * k_[:, None] * (j_ - fr)); A_, w_ = E_[:, :-1] - E_[:, -1:], np.eye(8)[3]
        for _ in range(0 if fr == 0.0 else 60):              # Lawson iteration: least squares -> minimax
            W_ = np.sqrt(q_)[:, None]; b_ = (1 - E_[:, -1])[:, None]
            u_ = np.linalg.lstsq(np.r_[(W_ * A_).real, (W_ * A_).imag], np.r_[(W_ * b_).real, (W_ * b_).imag][:, 0], rcond=None)[0]
            w_ = np.r_[u_, 1 - u_.sum()]; q_ = q_ * (np.abs(E_ @ w_ - 1) + 1e-12); q_ /= q_.sum()
        _PT8_W[fr] = w_
    return _PT8_W[fr].copy()

def recip_rot_sources(x, y, z, comp, amp=1.0, n=None, d=1.0, order=None, **stf):
''')
rep("        return [dict(x=x, y=y, z=z, type='dc', MT=M, M0=amp, **stf)]\n    if comp == 'rot_x':", '''        if (order or ROT_ORDER) == 4:
            return [dict(x=x, y=y, z=z, type='dc', MT=M, M0=amp, **stf)]
        assert z >= 4 * d or not M[:, 2].any(), f"recip_rot_sources order 8: vertical arms need a depth >= {4 * d:g} m"
        terms = [(p_, q_, M[p_, q_]) for p_ in range(3) for q_ in range(3) if M[p_, q_] != 0.0]   # same arms as the buried satellites
    elif comp == 'rot_x':''')
rep('        for k_, w_ in c4:\n            pos = [x, y]; pos[q_] += k_ * d\n', '''        for k_, w_ in (c4 if (order or ROT_ORDER) == 4 else [(s_ * (m_ + 1), 12.0 * s_ * c_) for m_, c_ in enumerate(ROT_C[8]) for s_ in (1, -1)]):
            pos = [x, y, z]; pos[q_] += k_ * d
''')
rep("out.append(dict(x=pos[0], y=pos[1], z=0.0, type='force'", "out.append(dict(x=pos[0], y=pos[1], z=pos[2], type='force'")
rep("    ROT_N = len(rec_coords); ROT_SAT = []; _extra, _names = [], []\n", '''    ROT_N = len(rec_coords); ROT_SAT = []; _extra, _names = [], []
    ROT_ORDER = int(C['rot_strain'].get('order') or ROT_ORDER); assert ROT_ORDER in ROT_C, f"rot_strain order {ROT_ORDER}: 4 | 8"
''')
rep('            for m_ in (-2, -1, 1, 2):\n', "            for m_ in ((-2, -1, 1, 2) if ROT_ORDER == 4 or (an_ == 'z' and pz_ < 4 * ROT_D) else (-4, -3, -2, -1, 1, 2, 3, 4)):\n")
rep('                if (ax_, 1) in sat:\n', '''                if (ax_, 4) in sat:                          # v27r: 8-point minimax arms
                    G_[r_, :, ax_] = sum(c_ * (V_[:, sat[(ax_, m_ + 1)]] - V_[:, sat[(ax_, -m_ - 1)]]) for m_, c_ in enumerate(ROT_C[8])) / ROT_D
                elif (ax_, 1) in sat:
''')
rep('    n0 = np.floor(f_ + 1e-9).astype(int)\n    fr = np.clip(f_ - n0, 0.0, 1.0)\n    fr[np.abs(fr) < 1e-9] = 0.0 ', '''    n0 = np.floor(f_ + 1e-9).astype(int)
    if PT8:                                                  # v27r: 8 points per axis (one where the position is on a node)
        ax_ = [[(int(i_), w_) for i_, w_ in zip(range(n_ - 3, n_ + 5), pt8_w(v_ - n_)) if abs(w_) > 1e-12] for n_, v_ in zip(n0, f_)]
        assert ax_[2][0][0] >= F_KMIN[comp], f"FD_PT8: force at {pos}: 8-point z stencil reaches the surface rows (use a z on the grid of {comp})"
        return [((i_, j_, k_), float(a_ * b_ * c_)) for i_, a_ in ax_[0] for j_, b_ in ax_[1] for k_, c_ in ax_[2]]
    fr = np.clip(f_ - n0, 0.0, 1.0)
    fr[np.abs(fr) < 1e-9] = 0.0 ''')
rep('    w = fornberg(float(s), idx.astype(float), 0)\n', "    w = pt8_w(s - np.floor(s + 1e-9)) if PT8 and n == 8 and start == int(np.floor(s + 1e-9)) - 3 else fornberg(float(s), idx.astype(float), 0)\n")
rep("        else:\n            n0 = int(np.floor(f_[a] + 1e-9))\n            fr =", '''        elif PT8:
            n0 = int(np.floor(f_[a] + 1e-9)); w_ = pt8_w(f_[a] - n0)
            out.append((np.arange(n0 - 3, n0 + 5)[w_ != 0.0], w_[w_ != 0.0]))
        else:
            n0 = int(np.floor(f_[a] + 1e-9))
            fr =''')
rep('for j_, wj in zip(*_ax[1]) if wi * wj > 1e-12}', 'for j_, wj in zip(*_ax[1]) if abs(wi * wj) > 1e-12}')
open(sys.argv[2], 'w').write(s)
