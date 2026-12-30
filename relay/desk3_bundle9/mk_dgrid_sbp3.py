"""mk_dgrid_sbp3.py (desk 3, F6 / F8): python mk_dgrid_sbp3.py IN.py OUT.py      IN = dgrid_run_sbp.py or dgrid_run_sbp2.py (after mk_dgrid_sbp.py, with or without mk_dgrid_sbp2.py)
1. FD_FS=sym8 (desk 5 H5) with FD_DG_COUPLE=sbp: H5 keeps its z stencils in tables, which the 'fd_order=2' replacement does not reach: 2nd-order rows at z_I, rows cut at k_I.
   Here the table rows next to z_I (all rows > _ke + 3 = k_I - 3) become the plain SO4 stencil, halo row k_I + 1 included. Done in the source text of the fine role.
2. The unstretched coupling (no FD_DG_ZST) must be asked for: FD_DG_SBP_UNSTR=1, z_I = multiple of the fine h. A forgotten FD_DG_ZST stops here with a clear message.
3. The extra coarse -> fine row goes through desk 2's index translation if FD_FINE_XCONTIG is on.
FD_DG_COUPLE unset: unchanged operators."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
rep("    SRC_SBP = compile(_t.replace('fd_order=2', 'fd_order=4'), str(bench), 'exec')\n", r"""    _t = _t.replace('fd_order=2', 'fd_order=4')
    if os.environ.get('FD_FS'):                                      # H5 tables
        _a, _b = "M_[k_, k_ + q_] if 0 <= k_ + q_ < n_z else 0.0", "    FS_TAB, FS_EXTRA = {}, []\n"
        assert _t.count(_a) == 1 and _t.count(_b) == 1, 'FD_DG_COUPLE=sbp + FD_FS: z tables of mk_v27f1.py not found'
        _t = _t.replace(_a, "SB4_[key_[1]].get(q_, 0.0) if k_ > _ke + 3 else " + _a)
        _t = _t.replace(_b, "    SB4_ = {'n': {-2: 1 / 24, -1: -9 / 8, 0: 9 / 8, 1: -1 / 24}, 'h': {-1: 1 / 24, 0: -9 / 8, 1: 9 / 8, 2: -1 / 24}}\n" + _b)
        print('[dgrid] sbp + FD_FS: table rows next to z_I set to SO4 across z_I', flush=True)
    SRC_SBP = compile(_t, str(bench), 'exec')
""")
if 'SB2 = SBP and not' in s:
    rep("SB2 = SBP and not os.environ.get('FD_DG_ZST')                       # F6\n", "SB2 = SBP and not os.environ.get('FD_DG_ZST')                       # F6\n"
        "assert not SB2 or os.environ.get('FD_DG_SBP_UNSTR') == '1', 'FD_DG_COUPLE=sbp: FD_DG_ZST is not set. Set it (stretched), or FD_DG_SBP_UNSTR=1 with z_I = multiple of the fine h'\n"
        "print('[dgrid] coupling:', 'present' if not SBP else 'sbp unstretched (ghost-row closure)' if SB2 else 'sbp stretched', flush=True)\n")
rep("X_c2f[ph].append(Eq(FF[nm][ft + 1 if ph == 'v' else ft, fx, fy, KI + 1], val))", "X_c2f[ph].append(Fn.get('XC_EQ', Eq)(FF[nm][ft + 1 if ph == 'v' else ft, fx, fy, KI + 1], val))")
open(sys.argv[2], 'w').write(s)
