"""python mk_dgrid_yw.py dgrid_run.py dgrid_run_yw.py    H3: FD_YWIN=1 in the dgrid driver (needs a main code with mk_v27w.py). Unset = same calls.
Every step: y_m / y_M of all operators from Fn['y_range'] (fine index in multiples of R, so both grids get the same window). Relies on the
lines CALLS.append((nm_, cf, V, im, iM)), "TC = {nm_: 0.0 ..." and the two lines at the top of the time loop."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep("TC = {nm_: 0.0 for nm_, *_ in CALLS}\n", '''TC = {nm_: 0.0 for nm_, *_ in CALLS}
YW, YW_N, YW_LAST = [], 0, None                                     # moving y window (H3)
if os.environ.get('FD_YWIN') == '1':
    for (nm_, cf, V, im, iM), (_, o) in zip(CALLS, SEQ):
        IX = {p.name: i for i, p in enumerate(o.parameters) if p.name in ('y_m', 'y_M') or p.name[:6] in ('y_ltkn', 'y_rtkn')}
        for i in IX.values():
            V[i] = ctypes.c_int(int(getattr(V[i], 'value', V[i])))
        YW.append((nm_ in ('Cv', 'Cs', 'X3', 'X6'), V, {k: (i, V[i].value) for k, i in IX.items()}))
def set_window(n):
    """y_m, y_M and slab thicknesses of every call for step n; returns the number of fine y planes."""
    global YW_LAST
    r = Fn['y_range'](n, n); w = (Fn['y_args'](*r, R), Cn['y_args'](*r))
    if w != YW_LAST:
        for co, V, IX in YW:
            (a, b), ny = w[co], (ncy if co else nfy)
            for k, (i, v0) in IX.items():
                V[i].value = a if k == 'y_m' else b if k == 'y_M' else 0 if (a > 0 if k[2] == 'l' else b < ny - 1) else v0
        YW_LAST = w
    return w[0][1] - w[0][0] + 1
''')
rep('''for n in range(1, NS - 1):
    for nm_, cf, V, im, iM in CALLS:
''', '''for n in range(1, NS - 1):
    YW_N += set_window(n) if YW else 0
    for nm_, cf, V, im, iM in CALLS:
''')
rep("npts = int(np.prod(sf) + np.prod(sc))\n", '''npts = int(np.prod(sf) + np.prod(sc))
if YW:
    print(f"[dgrid] FD_YWIN: {100 * YW_N / (nfy * (NS - 2)):.1f} % of the y planes computed", flush=True)
''')
open(sys.argv[2], 'w').write(s)
