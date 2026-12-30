"""mk_so8layer3.py  so8layer2.py  so8layer3.py   (desk chat, task D1, 30.12.2026)
Adds the energy-conserving interface blocks (IIM-E) to the 2D waveguide harness. All switches unset -> equations, dt and output unchanged.
  FD_L_IIM=<n3c_iim_table.json>  use the fitted row blocks at both interfaces (output name gets _iim)
  FD_L_DIP=<slope>               dipping layer base z2(x) = FD_L_Z2 + slope (x - 300 m), per column (output name gets _dip..)
  FD_L_DT=<s>  FD_L_T=<s>        other time step / duration (output name gets _dt.. / _T..)"""
import sys
s = open(sys.argv[1]).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:60]); s = s.replace(old, new)
rep("import numpy as np, sys, time, os\n", "import numpy as np, sys, time, os, json\n")
rep("nt = int(round(T / dt))\n", "dt = float(os.environ.get('FD_L_DT', dt)); T = float(os.environ.get('FD_L_T', T))\nnt = int(round(T / dt))\nIIM = os.environ.get('FD_L_IIM', ''); DIP = float(os.environ.get('FD_L_DIP', '0'))\n")
rep("f.data[:] = a[None, :].astype(np.float32); return f", "f.data[:] = (a if a.ndim == 2 else a[None, :]).astype(np.float32); return f")
rep("l2m, lam = F('l2m', M2n)", '''if DIP:
    zb = {hx: z2 + DIP * ((np.arange(g.shape[0]) + 0.5 * hx) * h - 300.0) for hx in (0, 1)}; col = {}      # base depth at x nodes / x half points
    for key, zc, hx, i in (('M2n', zn, 0, 0), ('MUn', zn, 0, 1), ('RHn', zn, 1, 2), ('MUh', zh, 1, 1), ('RHh', zh, 0, 2)):
        rows = []
        for z2 in zb[hx]: rows.append(avg(zc)[i])
        col[key] = np.array(rows)
    M2n, MUn, RHn, MUh, RHh = (col[q] for q in ('M2n', 'MUn', 'RHn', 'MUh', 'RHh')); z2 = float(os.environ.get('FD_L_Z2', '525'))
l2m, lam = F('l2m', M2n)''')
rep("zs = 512.5; f0 = 10.0;", '''if IIM:
    # row blocks: arrays W[q][m + 1, k] = weight of row k + m in row k (m = -1, 0, 1), piecewise-constant media outside the blocks
    tab = json.load(open(IIM)); nT = tab['n']; a, b = tab['hard'], tab['soft']
    def weights(z2):
        W = {}; inn = lambda zz: (zz >= z1) & (zz < z2)
        for q, half in (('Bx', 0), ('Bz', 1), ('Cz', 0), ('Cs', 1), ('X', 0), ('L', 0)):
            w = np.zeros((3, nz)); w[1] = np.where(inn(zh if half else zn), b[q], a[q])
            for zi, top in ((z1, True), (z2, False)):
                r = (zi - zn[0]) / h; k0 = int(np.floor(r + 1e-6)); tt = max(r - k0, 0.0); i = int(round(tt * nT)); k0, i = (k0 + 1, 0) if i == nT else (k0, i)
                S = 1 if i else 0; i = i if top else (nT - i if i else 0)
                B = np.array(tab['blocks'][q][i]) * tab['scale'][q]; n = len(B)          # rows k0-1 .. k0-1+n-1 (hard above, soft below)
                rows = k0 - 1 + np.arange(n)
                if not top: rows = k0 + (S - half) - (np.arange(n) - 1)                   # mirror image
                w[:, rows] = 0
                for p in range(n):
                    for c in range(n):
                        if abs(rows[c] - rows[p]) <= 1: w[rows[c] - rows[p] + 1, rows[p]] = B[p, c]
                        else: assert B[p, c] == 0
            W[q] = w
        LT = np.zeros((3, nz)); LT[1] = W['L'][1]; LT[2, :-1] = W['L'][0, 1:]; LT[0, 1:] = W['L'][2, :-1]
        W['LT'] = LT
        return W
    if not DIP: W = weights(z2)
    else:                                                                          # blocks per column: SPD at every x -> still energy-conserving
        cw = {hx: [weights(q) for q in zb[hx]] for hx in (0, 1)}; W = {q: np.array([c[q] for c in cw[hx]]).transpose(1, 0, 2) for q, hx in (('Bx', 1), ('Bz', 0), ('Cz', 0), ('Cs', 1), ('X', 0), ('L', 0), ('LT', 0))}
    def rowmix(q, f, stg):                                                         # sum_m W_m(z) f(z + m h)
        return sum(F(f'{q.lower()}w{m + 1}', W[q][m + 1], stg) * f.shift(z, m * z.spacing) for m in (-1, 0, 1))
    # temporaries are TimeFunctions written at t + dt: with plain Functions Devito hoists ea / rz (no time field on the rhs) out of the time loop -> zero stress
    TMP = lambda nm, stg: TimeFunction(name=nm, grid=g, staggered=stg, space_order=SO, time_order=1).forward
    fx, fz, exx, ezz, exz = TMP('fx', x), TMP('fz', z), TMP('exx', NODE), TMP('ezz', NODE), TMP('exz', (x, z)); ea, rz = TMP('ea', NODE), TMP('rz', NODE)
    eqs = [Eq(fx, txx.dx + txz.dy), Eq(fz, txz.dx + tzz.dy),
           Eq(vx.forward, dm * (vx + dt * rowmix('Bx', fx, x))), Eq(vz.forward, dm * (vz + dt * rowmix('Bz', fz, z))),
           Eq(exx, vx.forward.dx), Eq(ezz, vz.forward.dy), Eq(exz, vx.forward.dy + vz.forward.dx),
           Eq(ea, ezz + rowmix('L', exx, NODE)), Eq(rz, rowmix('Cz', ea, NODE)),
           Eq(tzz.forward, dm * (tzz + dt * rz)), Eq(txx.forward, dm * (txx + dt * (rowmix('LT', rz, NODE) + rowmix('X', exx, NODE)))),
           Eq(txz.forward, dm * (txz + dt * rowmix('Cs', exz, (x, z))))]
zs = 512.5; f0 = 10.0;''')
rep("_to = np.arange(12500) * 4e-4", "_to = np.arange(int(round(T / 4e-4))) * 4e-4")          # 12500 samples for the default T = 5 s
rep("(f'_z{z2:g}' if z2 != 525.0 else '') + '.npy'", "(f'_z{z2:g}' if z2 != 525.0 else '') + (f'_dip{DIP:g}' if DIP else '') + ('_iim' if IIM else '') + (f\"_dt{dt:g}\" if 'FD_L_DT' in os.environ else '') + (f\"_T{T:g}\" if 'FD_L_T' in os.environ else '') + '.npy'")
open(sys.argv[2], 'w').write(s)
