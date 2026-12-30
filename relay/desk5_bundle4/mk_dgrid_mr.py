"""python mk_dgrid_mr.py dgrid_run.py dgrid_run_mr.py    H4: several source types per build in the dgrid driver (main code with mk_v27r.py + mk_v27x.py,
FD_RUNS set). Also on top of mk_dgrid_yw.py. Everything from the first "for a_, n_ in PIN.values():" to the end of the file runs once per tag; between
runs all state arrays of both grids and the coarse -> fine buffers are zeroed on the host, then pinned again. Outputs dg_traces_<tag>.npy etc.
Unset FD_RUNS = one pass, same file names. Extra coupling state of another driver version (LTS, sbp) must be added to the zeroing."""
import sys, textwrap
s = open(sys.argv[1]).read()
key = "for a_, n_ in PIN.values():\n    ACC.acc_copyin(a_, n_)\n"
assert s.count(key) == 1, s.count(key)
i = s.index(key); head, tail = s[:i], s[i:]
def rep(a, b):
    global tail
    assert tail.count(a) == 1, (tail.count(a), a); tail = tail.replace(a, b)
rep("for n in range(1, NS - 1):\n", "for n in range(1 if K_ == 0 else 0, NS - 1):\n")            # step 0 of the first run came through apply
for f in ('dg_traces.npy', 'dg_final_fine.npz', 'dg_summary.json'):
    rep(f"'{f}'", "f'" + f.replace('.', "{TAG_}.") + "'")
head += '''RUNS_ = Fn.get('RUNS') or ['']
def next_run(k):
    """zero state on the host (device copies are gone), source data of run k."""
    for ns in (Fn, Cn):
        ns['reset_state']()
    for b_ in BUF.values():
        b_.data[:] = 0
    for sf_ in Fn['REC_SFS']:
        sf_.data[:] = 0
    Fn['select_run'](k)
'''
tail = "for K_, TAG_ in enumerate(RUNS_):\n    TAG_ = '_' + TAG_ if TAG_ else ''\n    if K_:\n        next_run(K_)\n        print(f\"[dgrid] run {TAG_[1:]} ({K_ + 1} of {len(RUNS_)}), no build\", flush=True)\n" + textwrap.indent(tail, '    ')
open(sys.argv[2], 'w').write(head + tail)
