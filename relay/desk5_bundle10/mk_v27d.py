"""mk_v27d.py IN OUT (H9): FD_BAND=low|high, source band split; after mk_v27y + mk_v27b. Unset = bitwise."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
rep("# FULL_MPI_v27b.py: +", "# FULL_MPI_v27d.py: + FD_BAND / FD_BAND_FC / FD_BAND_SIGMA (band split); unset = v27j\n# FULL_MPI_v27b.py: +")
rep("def _recip_case():\n", '''BAND, BAND_FC = os.environ.get('FD_BAND', ''), float(os.environ.get('FD_BAND_FC', '7'))   # v27d (H9): low + high = full source, delayed by BAND_T0
BAND_SG = float(os.environ.get('FD_BAND_SIGMA', '0.5'))     # [Hz] low(f) = 1/2 erfc((|f| - fc) / (sqrt(2) sigma)), zero phase; high = 1 - low
BAND_T0 = round(np.ceil(3.2 / (2 * np.pi * BAND_SG) / 0.02) * 0.02, 6)   # [s] half length of the filter = delay of both bands
assert BAND in ('', 'low', 'high'), f"FD_BAND = {BAND!r}: 'low' | 'high'"
assert BAND != 'low' or os.environ.get('FD_Q_CB2') != '1' or os.environ.get('FD_Q_FIT'), "FD_BAND=low: FD_Q_CB2 needs its own FD_Q_FIT"
def band_src(src_fn, s_, label, t_):
    """source history of one band: low = s * l(t), l = sin(2 pi fc t) / (pi t) exp(-(2 pi sigma t)^2 / 2), |t| <= T0; high = s - low."""
    if not BAND:
        return src_fn(s_, label)
    from scipy.signal import fftconvolve
    dt_ = t_[1] - t_[0]; u_ = np.arange(int(np.floor(2 * BAND_T0 / dt_)) + 1) * dt_ - BAND_T0
    l_ = 2 * BAND_FC * np.sinc(2 * BAND_FC * u_) * np.exp(-(2 * np.pi * BAND_SG * u_)**2 / 2)
    low_ = dt_ * fftconvolve(src_fn(s_, label), l_)[:t_.size]
    if BAND == 'low':
        return low_
    return src_fn(dict(s_, tb=s_['tb'] + BAND_T0, te=None if s_['te'] is None else s_['te'] + BAND_T0), label) - low_

def _recip_case():
''')
rep("    h_  = float(os.environ.get('FD_H', '2.5')) ", "    h_  = float(os.environ.get('FD_H', '5' if BAND == 'low' else '2.5')) ")
rep("    fmax = float(os.environ.get('FD_FMAX', '10' if h_ <= 3.4 else '5'))\n", '''    fmax = float(os.environ.get('FD_FMAX', '10' if h_ <= 3.4 else '5'))
    assert not BAND or os.environ.get('FD_FMAX'), "FD_BAND: give FD_FMAX of the full band (the same in both bands)"
    fsrc, fmax = fmax, min(fmax, BAND_FC + 3 * BAND_SG) if BAND == 'low' else fmax      # v27d: source of the full band, grid and Q of the low band
''')
s_ = "stf='gabor', fp=0.5 * fmax, gama=2.0"; assert s.count(s_) == 2; s = s.replace(s_, "stf='gabor', fp=0.5 * fsrc, gama=2.0")
rep("f_max=fmax, h=h_, T_end=70.0, dt_out=0.01,", "f_max=fmax, h=h_, T_end={'': 70.0, 'low': 60.0 + BAND_T0, 'high': 35.0 + BAND_T0}[BAND], dt_out=0.01,")
rep("_h{h_:g}' + ('' if fmax == 10.0 else f'_f{fmax:g}'),", "_h{h_:g}' + ('' if fsrc == 10.0 else f'_f{fsrc:g}'),")
rep("os.environ.get('FD_Q_FIT', '6,24')", "os.environ.get('FD_Q_FIT', '5,24' if BAND == 'high' else '6,24')")
rep("(0.85 if CB2 else C['cg_theta']))", "(0.85 if CB2 else 0.7 if BAND == 'low' else C['cg_theta']))")
rep("SRC_MN = [source_moment(s, 'source' if LEGACY else f\"source {i}{' (force)' if s['type'] == 'force' else ''}\")",
    "SRC_MN = [band_src(source_moment, s, 'source' if LEGACY else f\"source {i}{' (force)' if s['type'] == 'force' else ''}\", t_nodes)")
rep("LABEL = C['label']\n", "LABEL = C['label'] if not BAND else f\"{C['label'] or ''}_{BAND}{BAND_FC:g}\".strip('_')\n")
rep("if ROOT:\n    os.makedirs(OUT_ROOT, exist_ok=True)\n", '''if ROOT:
    os.makedirs(OUT_ROOT, exist_ok=True)
    if BAND:                                                 # v27d: for band_merge.py
        import json
        json.dump(dict(band=BAND, fc=BAND_FC, sigma=BAND_SG, t0=BAND_T0, dt=float(dt), h=float(h), dt_out=float(dt_out), t_end=float(T_end)),
                  open(os.path.join(OUT_ROOT, 'band.json'), 'w'))
        rprint(f"FD_BAND={BAND}: split at {BAND_FC:g} Hz, sigma {BAND_SG:g} Hz, both bands delayed by {BAND_T0:g} s")
''')
rep("    np.savez(os.path.join(OUT_ROOT, f'{RUN}_results.npz'), t=t_out, num=num_out,\n",
    "    np.savez(os.path.join(OUT_ROOT, f'{RUN}_results.npz'), t=t_out, num=num_out,\n             **(dict(band=BAND, band_fc=BAND_FC, band_sigma=BAND_SG, band_t0=BAND_T0) if BAND else {}),\n")
rep("and _k0 >= 8 and (ZST", "and _k0 >= 5 and (ZST"); rep("(z = k h), k >= 8, uniform", "(z = k h), k >= 5, uniform")
open(sys.argv[2], 'w').write(s)
