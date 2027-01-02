# mk_v27z.py (desk 5, H17 part 1): finer h_z at the top.  z_stretch key "h_top" [m] (also inside FD_DG_ZST) or FD_ZTOP=<h_top>,<z> (normal run):
#   spacing h_top from the surface down to z_uniform, then ONE geometric ramp to r_max h.  x, y keep h.  Needs FD_FS=sym8 FD_SO_Z=8 (weights in units of h_top).
#   Force, surface receivers, base blocks (base on a half row of h_top) and the CFL limit follow.  Unset = bitwise.     python mk_v27z.py IN.py OUT.py
import sys
s = open(sys.argv[1]).read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
rep("if ZST is not None:\n    assert MED_KIND in ('layered', 'functions'), \"z_stretch: 'layered'", """if os.environ.get('FD_ZTOP') and DG_ROLE == '':              # v27z (H17): normal run, h_top to z, ramp to h
    assert ZST is None, "FD_ZTOP: the case has z_stretch already (use its key h_top)"
    ZST = dict(zip(('h_top', 'z_uniform'), (float(v_) for v_ in os.environ['FD_ZTOP'].split(','))), r_max=1.0, growth=0.16)
ZST_T = float((ZST or {}).get('h_top', h)) / h               # v27z: h_z / h in the uniform top (1: as before)
if ZST_T != 1.0:
    assert 0 < ZST_T <= 1 and not ZST.get('auto') and os.environ.get('FD_FS') == 'sym8' and FREE_SURFACE == 'wafda', "h_top: h_top <= h, no 'auto', FD_FS=sym8"
    oz = -OZ_N * h * ZST_T
if ZST is not None:
    assert MED_KIND in ('layered', 'functions'), \"z_stretch: 'layered'""")
rep("    assert ZST_RM >= 1.0 and ZST_GR > 0.0\n    ZST_KU = int(np.ceil((float(ZST['z_uniform']) - oz) / h - 1e-9))\n    ZST_LR = max(1.0, np.log(ZST_RM) * np.pi / (2.0 * ZST_GR))",
    "    assert ZST_RM >= 1.0 and ZST_GR > 0.0\n    ZST_KU = int(np.ceil((float(ZST['z_uniform']) - oz) / (h * ZST_T) - 1e-9))\n    ZST_LR = max(1.0, np.log(ZST_RM / ZST_T) * np.pi / (2.0 * ZST_GR))")
rep("        return np.exp(np.log(ZST_RM) * 0.5 * (1.0 - np.cos(np.pi * u)))\n", "        return ZST_T * np.exp(np.log(ZST_RM / ZST_T) * 0.5 * (1.0 - np.cos(np.pi * u)))\n")
rep("_gr = ZST_KU + np.concatenate(", "_gr = ZST_KU * ZST_T + np.concatenate(")
rep("        return np.where(kf <= ZST_KU, kf, np.where(", "        return np.where(kf <= ZST_KU, kf * ZST_T, np.where(")
rep("    k_surf = int(round(-oz / h - 0.5))\n    assert np.isclose(oz + (k_surf + 0.5) * h, 0.0)", "    k_surf = int(round(-oz / (h * ZST_T) - 0.5))\n    assert np.isclose(oz + (k_surf + 0.5) * h * ZST_T, 0.0)")
rep("if TAU_EPS > 0:                                              # Rayleigh damping: dt^2", """if ZST_T != 1.0:                                             # v27z: z term of the CFL sum with h_top (rock in the top rows assumed)
    assert SYM8 and ZST_KU >= 8, "h_top needs FD_FS=sym8 FD_SO_Z=8 in this role and >= 8 uniform rows"
    _old, dt_max = dt_max, h / (vp_cfl * np.sqrt(2 * (np.sum(np.abs(SOXY_C)) if SOXY else np.sum(c_SO))**2 + (np.sum(np.abs(FS_C8)) / ZST_T)**2))
    rprint(f"h_top {h * ZST_T:g} m (h {h:g}) to row {ZST_KU} (z = {ZOF(ZST_KU):.3f} m): CFL limit {dt_max:.4e} s = {dt_max / _old:.4f} x before; "
           f"half rows below the ramp (z_I): {[round(float(ZOF(np.ceil(ZST_KU + ZST_LR) + 3.5 + i_)), 3) for i_ in range(6)]}")
if TAU_EPS > 0:                                              # Rayleigh damping: dt^2""")
rep("WF[key] = WF.get(key, 0.0) + s['fvec'][p] * w * 0.375 * cs * fz_ * h\n", "WF[key] = WF.get(key, 0.0) + s['fvec'][p] * w * 0.375 * cs * fz_ * h * ZST_T\n")
rep("QUAD_W, SLOPE_C = np.array(FS_RX[:2]), FS_RX[2] * h\n", "QUAD_W, SLOPE_C = np.array(FS_RX[:2]), FS_RX[2] * h * ZST_T\n")
rep("_inc(v_, k_, c_ * s_[t, x, y, j_] / h)", "_inc(v_, k_, c_ * s_[t, x, y, j_] / float(ZST_S(k_ + (0.5 if a_ == 'h' else 0.0)) * h if ZST_T != 1 else h))")
rep("vz[t+1, x, y, j_] for j_ in range(7)) / h\n", "vz[t+1, x, y, j_] for j_ in range(7)) / (h * ZST_T)\n")
rep("v_[t+1, x, y, j_] for j_ in range(1, 8)) / h + sum(", "v_[t+1, x, y, j_] for j_ in range(1, 8)) / (h * ZST_T) + sum(")
rep("    _k0 = int(round(_zb / h)); _kn", "    _k0 = int(round(_zb / (h * ZST_T))); _kn")
rep("abs(_zb - _k0 * h) < 1e-6 * h and", "abs(_zb - _k0 * h * ZST_T) < 1e-6 * h and")
# material averaging of x-z media with z_stretch: v27j sampled the cells at uniform depths (harmless while everything below the uniform zone is one rock)
rep("        lz = zcs[0] - h/2 + np.arange(2 * n_z + 1) * h/2\n", "        lz = zcs[0] - h/2 + np.arange(2 * n_z + 1) * h/2 if ZST is None else ZOF(OFF[loc[2]] - 0.5 + np.arange(2 * n_z + 1) * 0.5)\n")
rep("zcs[k_] + SUBZ[None, None, None, :])", "zcs[k_] + DZR[loc[2]][k_] * SUBZ[None, None, None, :])")
rep("            qz = zcs[iz_][:, None, None, None] + SUBZ[None, None, None, :]\n", "            qz = zcs[iz_][:, None, None, None] + DZR[loc[2]][iz_][:, None, None, None] * SUBZ[None, None, None, :]\n")
open(sys.argv[2], 'w').write(s)
