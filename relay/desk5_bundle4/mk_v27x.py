"""python mk_v27x.py FULL_MPI_v27r.py FULL_MPI_v27x.py    H4 part 2 (needs mk_v27r.py first): all source types of a station with one build.
Sources with a key run=<tag>: one run per tag (in order of appearance); every tag uses the same sparse points, only the source data change, so the
operator, the setup and the opt check are used once. Outputs <RUN>_<tag>_*. RECIP: FD_RUNS=fx,fy,fz,rx,ry,rz,a0,a90 (forces, rotation, axial strain
along <deg> from x). FD_REC_MEM=<GB>: rec_chunk from a budget for the receiver buffers. Unset = v27j."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('# FULL_MPI_v27r.py: +', '# FULL_MPI_v27x.py: + source key run / FD_RUNS (several runs per build), FD_REC_MEM\n# FULL_MPI_v27r.py: +')
rep("        sources=[dict(type='force', x=float(stations_x[sta]), y=0.0, z=0.0, F0=1.0, dir=fd,\n                      stf='gabor', fp=0.5 * fmax, gama=2.0, kind='moment')],", '''        sources=[dict(type='force', x=float(stations_x[sta]), y=0.0, z=0.0, F0=1.0, dir=fd,
                      stf='gabor', fp=0.5 * fmax, gama=2.0, kind='moment')] if not os.environ.get('FD_RUNS') else
                _recip_runs(float(stations_x[sta]), h_, dict(stf='gabor', fp=0.5 * fmax, gama=2.0, kind='moment')),''')
rep("        label=f'S{sta:02d}{fd}_{qm}", "        label=f'S{sta:02d}{fd if not os.environ.get(\"FD_RUNS\") else \"\"}_{qm}")
rep('PT8, ROT_ORDER = ', '''def _recip_runs(x_, h_, stf):
    """v27x (H4): sources of all runs FD_RUNS at the surface station x_, tagged run=<tag>."""
    out = []
    for q in os.environ['FD_RUNS'].split(','):
        n_ = (np.cos(np.deg2rad(float(q[1:]))), np.sin(np.deg2rad(float(q[1:]))), 0.0) if q[0] == 'a' else None
        out += [dict(s_, run=q) for s_ in ([dict(type='force', x=x_, y=0.0, z=0.0, F0=1.0, dir=q[1], **stf)] if q[0] == 'f' else
                                           recip_rot_sources(x_, 0.0, 0.0, 'axial' if q[0] == 'a' else 'rot_' + q[1], n=n_, d=h_, **stf))]
    return out
PT8, ROT_ORDER = ''')
rep('SRC, eq_src, n_pts = {}, [], {}\n', '''SRC, eq_src, n_pts = {}, [], {}
RUNS = list(dict.fromkeys(s_['run'] for s_ in SOURCES if s_.get('run')))   # v27x: run tags
assert not RUNS or (all(s_.get('run') for s_ in SOURCES) and not OOC_LT and not RESIDENT and not HAVE_MPI), \\
    "source key 'run': on all sources; not with OOC, FD_GPU_RESIDENT, MPI"
SRC_FULL = {}
def select_run(k):
    """v27x: source data of run k (points of the other runs get zero)."""
    for c_, (d_, tag_) in SRC_FULL.items():
        SRC[c_].data[:] = d_ * (tag_ == RUNS[k])[None, :].astype(np.float32)
''')
rep('    SRC[cname] = sf\n', '''    SRC[cname] = sf
    if RUNS:
        SRC_FULL[cname] = (np.array(sf.data), np.array([SOURCES[i_]['run'] for i_, _, _ in pts]))
''')
rep('N_FORCE = sum(n_pts.values())\n', 'N_FORCE = sum(n_pts.values())\nif RUNS:\n    select_run(0)\n')
rep("REC_CHUNK = int(C['rec_chunk'])\n", '''REC_CHUNK = int(C['rec_chunk'])
if os.environ.get('FD_REC_MEM') and REC_CHUNK > 0:           # v27x: levels per apply from a budget [GB]; 3 components + 2 slope terms
    _lv = min(1.0, 4 * dt / dt_out) if os.environ.get('FD_REC_LEVELS', '1') == '1' and OUT_INTERP == 'cubic' else 1.0
    REC_CHUNK = max(1, int(float(os.environ['FD_REC_MEM']) * 1e9 / (4 * 5 * nrec * _lv)))
    rprint(f"FD_REC_MEM: rec_chunk {REC_CHUNK} of {num_steps} levels ({nrec} receivers incl. satellites)"
           + ("; WARNING: the dgrid driver needs the whole run in the buffers" if DG_ROLE and REC_CHUNK < num_steps else ""))
''')
rep("kw.get('time_M', num_steps - 2) - kw[TOFF.name] < NB", "kw.get('time_M', num_steps - 2) - kw.get('time_m', 0) < NB")   # v27a: toff is a compact row index
rep("(f'_{LABEL}' if LABEL else '')   # e.g.", "(f'_{LABEL}' if LABEL else '') + (f'_{RUNS[0]}' if RUNS else '')   # e.g.")
rep('    np.savez(os.path.join(OUT_ROOT, f\'{RUN}_results.npz\'), t=t_out, num=num_out,\n', '''    np.savez(os.path.join(OUT_ROOT, f'{RUN}_results.npz'), t=t_out, num=num_out,
             **(dict(run_tag=RUN.split('_')[-1], src_run=np.array([s_['run'] for s_ in SOURCES])) if RUNS else {}),
''')
rep('\n#RUN\n#region\n', '\nREC_KEEP = (rec_coords, rec_names, nrec)\n#RUN\n#region\n')
assert s.rstrip().endswith('barrier()\n#endregion')
s = s.rstrip() + '''
#MULTI-RUN
if RUNS and not DG_ROLE:                                     # v27x: regions RUN and SAVE again for the other tags (same operator)
    import shutil
    _txt = open(__file__).read(); _a, _b = _txt.index('\\n#RUN\\n#region'), _txt.rindex('\\n#MULTI-RUN')
    _code = compile('\\n' * _txt[:_a].count('\\n') + _txt[_a:_b], __file__, 'exec')
    for K_RUN in range(1, len(RUNS)):
        _old, RUN = RUN, RUN[:-len(RUNS[K_RUN - 1])] + RUNS[K_RUN]
        shutil.copy(os.path.join(OUT_ROOT, f'{_old}_setup.npz'), os.path.join(OUT_ROOT, f'{RUN}_setup.npz'))
        rec_coords, rec_names, nrec = REC_KEEP; reset_state(); select_run(K_RUN); t_k = perf_counter()
        exec(_code, globals()); rprint(f"run '{RUNS[K_RUN]}' ({K_RUN + 1} of {len(RUNS)}): {perf_counter() - t_k:.1f} s, no build")
'''
open(sys.argv[2], 'w').write(s)
