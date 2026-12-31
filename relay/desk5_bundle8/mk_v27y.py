"""python mk_v27y.py FULL_MPI_v27stage1.py FULL_MPI_v27stage1y.py    H7 (needs mk_v27x.py): FD_RUNS for every case with ONE surface point force
(RECIPBOX, ...), not only RECIP. The force is replaced by the runs FD_RUNS=fx,fy,fz,rx,ry,rz,a<deg> at the same x, y with the same time function;
amplitude F0 of the case for every run. A case whose sources already carry run tags (RECIP) is not touched. Unset FD_RUNS = same code path."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('# FULL_MPI_v27x.py: +', '# FULL_MPI_v27y.py: + FD_RUNS for any case with one surface point force\n# FULL_MPI_v27x.py: +')
rep('C = {**DEFAULTS, **CASES[CASE]}\n', '''C = {**DEFAULTS, **CASES[CASE]}
if os.environ.get('FD_RUNS') and not any(s_.get('run') for s_ in C['sources'] or []):   # v27y (H7)
    _s0 = C['sources'] or []
    assert len(_s0) == 1 and _s0[0].get('type') == 'force' and _s0[0].get('z') == 0.0 and C['h'], \\
        "FD_RUNS: the case needs exactly one point force at z = 0 and an explicit h"
    _s0 = dict(_s0[0]); _x0, _y0, _f0 = _s0['x'], _s0['y'], _s0['F0']
    _rr = _recip_runs(_x0, C['h'], {k_: v_ for k_, v_ in _s0.items() if k_ not in ('type', 'x', 'y', 'z', 'F0', 'dir')})
    C['sources'] = [dict(s_, y=s_['y'] + _y0, F0=s_['F0'] * _f0) for s_ in _rr]
    print(f"FD_RUNS: {len(C['sources'])} point forces for the runs {os.environ['FD_RUNS']} at ({_x0:g}, {_y0:g}, 0)")
''')
open(sys.argv[2], 'w').write(s)
