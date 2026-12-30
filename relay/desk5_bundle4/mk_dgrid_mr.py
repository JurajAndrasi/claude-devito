"""python mk_dgrid_mr.py dgrid_run.py dgrid_run_mr.py    H4, version 2 (30.12 22:00) for the GX10 driver 49d0541c and its yw version: several source types
per build (main code with mk_v27r.py + mk_v27x.py, FD_RUNS set). The file from the first "for a_, n_, _ in PIN.values():" + copyin on runs once per tag;
between runs all state arrays of both grids, the coarse -> fine buffers and the receiver buffers are zeroed on the host, then pinned again. Outputs
dg_traces_<tag>.npy etc. Unset FD_RUNS = one pass, same file names. Refuses LTS. Any array of the driver that is read before it is written within a step
must be zeroed too: give it as FD_MR_ZERO=<name of a dict or list in the driver>,... ."""
import sys
s = open(sys.argv[1]).read()
def one(cands, t):
    c = [k for k in cands if t.count(k) == 1]
    assert len(c) == 1, [(t.count(k), k) for k in cands]; return c[0]
i = s.index(one(["for a_, n_, _ in PIN.values():\n    ACC.acc_copyin(a_, n_)", "for a_, n_ in PIN.values():\n    ACC.acc_copyin(a_, n_)"], s))
head, tail = s[:i], s[i:]
loop = one(["for n in (range(1, NS - 1) if not LTSK else []):\n", "for n in range(1, NS - 1):\n"], tail)
tail = tail.replace(loop, loop.replace('range(1, NS - 1)', 'range(1 if K_ == 0 else 0, NS - 1)'))   # step 0 of the first run came through apply
for f in ('dg_traces.npy', 'dg_final_fine.npz', 'dg_summary.json'):
    q = one([f"'{f}'", f'"{f}"'], tail); tail = tail.replace(q, "f'" + f.replace('.', "{TAG_}.") + "'")
head += '''RUNS_ = Fn.get('RUNS') or ['']
assert len(RUNS_) == 1 or not globals().get('LTSK'), "FD_RUNS: not with LTS"
def next_run(k):
    """zero state on the host (device copies are gone), source data of run k."""
    for ns in (Fn, Cn):
        ns['reset_state']()
    for q_ in [BUF] + [globals()[z_] for z_ in os.environ.get('FD_MR_ZERO', '').split(',') if z_]:
        for b_ in (q_.values() if isinstance(q_, dict) else q_):
            b_.data[:] = 0
    for sf_ in Fn['REC_SFS']:
        sf_.data[:] = 0
    global YW_LAST, YW_N
    for _, V_, IX_ in globals().get('YW') or []:                # moving y window: full range and slab thicknesses back
        for i_, v0_ in IX_.values():
            V_[i_].value = v0_
    YW_LAST, YW_N = None, 0
    Fn['select_run'](k)
'''
head += "K_, TAG_ = 0, '_' + RUNS_[0] if RUNS_[0] else ''\n#MR-BEGIN\n"
tail = tail.rstrip() + '''
#MR-END
if len(RUNS_) > 1:                                              # the block between the marks again for every further run
    _t = open(__file__).read(); _a, _b = _t.index('\\n#MR-BEGIN\\n'), _t.rindex('\\n#MR-END\\n')
    _code = compile('\\n' * _t[:_a].count('\\n') + _t[_a:_b], __file__, 'exec')
    for K_ in range(1, len(RUNS_)):
        TAG_ = '_' + RUNS_[K_]; next_run(K_); print(f"[dgrid] run {RUNS_[K_]} ({K_ + 1} of {len(RUNS_)}), no build", flush=True)
        exec(_code, globals())
'''
open(sys.argv[2], 'w').write(head + tail)
