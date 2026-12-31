"""mk_dgrid_out.py IN OUT (H10): driver switch FD_RUN_NPZ=1: every run also writes the normal <RUN>_results.npz of the main code
(traces at dt_out, rotation / strain, surface maps, source and band data) by running its section SAVE. Last driver builder. Unset = unchanged."""
import sys, re
s = open(sys.argv[1]).read()
m = [q for q in re.finditer(r"^[ \t]*[^\n]*dg_summary[^\n]*$", s, re.M) if 'json' in q.group(0)]
assert len(m) == 1, f"{len(m)} lines write dg_summary"
ind = re.match(r"[ \t]*", m[0].group(0)).group(0)
blk = '''
if os.environ.get('FD_RUN_NPZ') == '1':                          # H10
    _tx = open(CODE).read(); _i, _j = _tx.index('\\n#SAVE (RECEIVERS)\\n#region'), _tx.rindex('\\n#MULTI-RUN')
    if 'KEEP_' not in globals():
        KEEP_ = {k_: Fn[k_] for k_ in ('rec_coords', 'rec_names', 'nrec', 'RUN')}; SAVE_ = compile('\\n' * _tx[:_i].count('\\n') + _tx[_i:_j], CODE, 'exec')
    Fn.update(KEEP_); _t1, _tk = (Fn.get('RUNS') or [''])[0], globals().get('TAG_', '')[1:]
    if _tk:
        Fn['RUN'] = Fn['RUN'][:-len(_t1)] + _tk
    _R = np.array(REC, dtype=np.float32); _ok = np.isfinite(_R).all(axis=(1, 2)); _nv = NS - 2 if _ok.all() else int(np.argmin(_ok)) - 1
    _R[_nv + 1:] = 0.0
    Fn.update(REC_ALL=_R, N_VALID=_nv, n_done=NS - 2, STOPPED=_nv < NS - 2, OUT_ROOT=str(OUT), SNAP_LOG=[], ENERGY_LOG=[], MON_LOG=[], V_MEAN_END=np.full(3, np.nan))
    _q = time.time(); exec(SAVE_, Fn); print(f"[dgrid] FD_RUN_NPZ: {Fn['RUN']}_results.npz, {time.time() - _q:.1f} s", flush=True); Fn.update(KEEP_)
'''
blk = '\n'.join(ind + l if l else l for l in blk.strip('\n').split('\n')) + '\n'
s = s[:m[0].start()] + blk + s[m[0].start():]
open(sys.argv[2], 'w').write(s)
