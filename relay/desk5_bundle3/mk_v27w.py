"""python mk_v27w.py FULL_MPI_v27j.py FULL_MPI_v27w.py    H3: stage-1 levers of plan_1h.md as switches. Unset = v27j; applies on top of v27m / v27s / v27q.
FD_CFL=<cfl_safety>, FD_DEPTH=<m> (z_bottom of the case domain), FD_YWIN=1: moving y window (only y that waves from the sources have reached and that can
still reach a receiver before T_end); FD_YWIN_M margin [m] (100), FD_YWIN_DT [s] between window updates (0.25). dgrid driver: mk_dgrid_yw.py."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('# FULL_MPI_v27j.py = v27i + FD_DG_ZST', '# FULL_MPI_v27w.py: + FD_CFL / FD_DEPTH / FD_YWIN (stage-1 levers; unset = v27j)\n# FULL_MPI_v27j.py = v27i + FD_DG_ZST')
rep('C = {**DEFAULTS, **CASES[CASE]}\n', '''C = {**DEFAULTS, **CASES[CASE]}
if os.environ.get('FD_CFL'):                                 # v27w (H3)
    C['cfl_safety'] = float(os.environ['FD_CFL'])
    CASES[CASE]['cfl_safety'] = C['cfl_safety']              # profile 'performance' must not override it
if os.environ.get('FD_DEPTH'):
    assert C['domain'] is not None, "FD_DEPTH: case without an explicit domain"
    C['domain'] = tuple(C['domain'][:4]) + (float(os.environ['FD_DEPTH']) * (-1.0 if C['frame'] == 'ENU' else 1.0),)
''')
rep('S_EVERY = int(SNAP[', '''if YWIN:
    rprint(f"FD_YWIN: v {vp_cfl:.0f} m/s, margin {YW_MARGIN:g} m, update every {YW_EVERY} steps")
S_EVERY = int(SNAP[''')
rep('if DG_ROLE and os.environ.get(\'FD_DG_SOLO\') != \'1\':         # v26x', '''# v27w (H3) moving y window
YWIN, YW_MARGIN = os.environ.get('FD_YWIN') == '1', float(os.environ.get('FD_YWIN_M', '100'))
YW_EVERY = max(1, int(round(float(os.environ.get('FD_YWIN_DT', '0.25')) / dt))) if YWIN else 0
if YWIN:
    assert not OOC_LT and not MIRROR and PLANE_WAVE is None and NPROCS == 1 and (DG_ROLE or not SPLIT_VS) and nrec, \\
        "FD_YWIN: point sources, receivers, one rank; not with OOC, mirror planes, FD_SPLIT_VS"
    _ys, _yr = np.atleast_2d(np.array(SRC_POS, dtype=float))[:, 1], np.asarray(rec_grid, dtype=float)[:, 1]
def y_range(n0, n1):
    """[m] y range needed by the steps n0 .. n1: |y - y_src| <= v t and |y - y_rec| <= v (T - t), + margin."""
    a, b = vp_cfl * (n1 + 1) * dt + YW_MARGIN, vp_cfl * (num_steps - 1 - n0) * dt + YW_MARGIN
    return max(_ys.min() - a, _yr.min() - b), min(_ys.max() + a, _yr.max() + b)
def y_args(lo, hi, q=1):
    """(y_m, y_M) for the range [lo, hi] m in multiples of q; an edge at or inside a y CPML slab -> grid edge (slab kept whole)."""
    i0 = int(np.floor((lo - origin[1]) / h)) // q * q; i1 = -(-int(np.ceil((hi - origin[1]) / h)) // q) * q
    return (0 if i0 <= WS['y_lo'] else i0), (n_y - 1 if i1 >= n_y - 1 - WS['y_hi'] else i1)
def y_kw(o, ym, yM):
    """apply arguments: a slab outside the window gets thickness 0 (its loops count from y_m / y_M)."""
    kw = {p_.name: 0 for p_ in o.parameters if (ym > 0 and p_.name.startswith('y_ltkn')) or (yM < n_y - 1 and p_.name.startswith('y_rtkn'))}
    return dict(kw, y_m=ym, y_M=yM)
if DG_ROLE and os.environ.get('FD_DG_SOLO') != '1':         # v26x''')
rep('for ev in (S_EVERY, E_EVERY, M_EVERY, NB_EVERY) if ev for n', 'for ev in (S_EVERY, E_EVERY, M_EVERY, NB_EVERY, YW_EVERY) if ev for n')
rep('        summary = apply_op(op, time_m=n0, time_M=stop, dt=dt)\n', '''        yw_ = y_args(*y_range(n0, stop)) if YWIN else None
        summary = apply_op(op, time_m=n0, time_M=stop, dt=dt, **(y_kw(op, *yw_) if YWIN else {}))
        YW_SUM = globals().get('YW_SUM', 0) + ((yw_[1] - yw_[0] + 1) * (stop + 1 - n0) if YWIN else 0)
''')
rep('''    t_tot = perf_counter() - t_run
    rprint(f"run: {len(stops)} chunks''', '''    t_tot = perf_counter() - t_run
    if YWIN:
        rprint(f"FD_YWIN: {100 * YW_SUM / (n_y * (n_done + 1)):.1f} % of the y planes computed")
    rprint(f"run: {len(stops)} chunks''')
open(sys.argv[2], 'w').write(s)
