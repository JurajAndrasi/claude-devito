#!/usr/bin/env python3
"""band_merge.py LOW HIGH OUT.npz [--tag fz] [--dt-out 0.01] [--taper 1.0]     (H9)   |   band_merge.py --selftest
Sum of the two bands of one station (FULL_MPI_v27d.py, FD_BAND=low / high). LOW, HIGH: a *_results.npz of a normal run or the
output folder of a dgrid run (dg_traces[_<tag>].npy, fine/band.json, fine/*_setup.npz for the receiver positions if present).
Steps: cubic spline to one dt_out, delay t0 of the source filter removed (t = 0 is the start of the full source), receivers
matched by position (the grids of the two bands have different receiver rows), high band tapered over its last --taper s, zero after it.
OUT: t, num (3, nrec, nt), rec_coords, all other series with a time axis, band_* parameters; other keys from HIGH with suffix-free names."""
import sys, os, glob, json, argparse
import numpy as np
from scipy.interpolate import CubicSpline

SERIES = ('num', 'rot_rate', 'strain_rate', 'axial_strain_rate', 'rot', 'strain', 'axial_strain')

def load(p, tag=''):
    """-> dict(t0, fc, sigma, band, series={name: (t, a)}, rec, meta); a has the receivers on axis 1, time on the last axis."""
    if os.path.isdir(p):
        f = os.path.join(p, f'dg_traces{"_" + tag if tag else ""}.npy'); b = json.load(open(os.path.join(p, 'fine', 'band.json')))
        r = np.load(f); n = r.shape[0]; r = np.concatenate([np.zeros((2,) + r.shape[1:]), r]).astype(float)   # half levels v^{n+1/2}, index n + 2
        # only the 4 levels around each multiple of dt_out are recorded, all others are 0 in the file: 4-point formula of the main code
        t = np.arange(int(np.floor((n - 6) * b['dt'] / b['dt_out']))) * b['dt_out']; u = t / b['dt'] - 0.5; m = np.floor(u + 1e-9).astype(int); q = u - m
        w = (-q * (q - 1) * (q - 2) / 6, (q + 1) * (q - 1) * (q - 2) / 2, -(q + 1) * q * (q - 2) / 2, (q + 1) * q * (q - 1) / 6)
        a = sum(w[j][:, None, None] * r[np.maximum(m - 1 + j + 2, 0)] for j in range(4)).transpose(1, 2, 0)
        g = glob.glob(os.path.join(p, 'fine', '*_setup.npz')); rec = np.load(g[0])['rec_coords'] if g and 'rec_coords' in np.load(g[0]).files else None
        return dict(t0=b['t0'], fc=b['fc'], sigma=b['sigma'], band=b['band'], series={'num': (t, a)}, rec=rec, meta={})
    z = np.load(p)
    assert 'band' in z.files, f"{p}: not written with FD_BAND"
    return dict(t0=float(z['band_t0']), fc=float(z['band_fc']), sigma=float(z['band_sigma']), band=str(z['band']), rec=z['rec_coords'],
                series={k: (z['t'], z[k]) for k in SERIES if k in z.files}, meta={k: z[k] for k in ('src_pos', 'src_run', 'run_tag', 'strain_comps', 'axial_dirs') if k in z.files})

def match(a, b, tol):
    """index pairs of receivers at the same place, in the order of a."""
    d = np.abs(a[:, None] - b[None]).max(-1); j = d.argmin(1); i = np.nonzero(d[np.arange(len(a)), j] < tol)[0]
    return i, j[i]

def merge(L, H, dt_out, taper=1.0):
    assert L['band'] == 'low' and H['band'] == 'high' and L['fc'] == H['fc'] and L['sigma'] == H['sigma'] and L['t0'] == H['t0'], "bands do not belong together"
    if L['rec'] is not None and H['rec'] is not None:
        iL, iH = match(L['rec'], H['rec'], 1e-3); rec = L['rec'][iL]
    else:
        n = L['series']['num'][1].shape[1]; assert n == H['series']['num'][1].shape[1], "receivers unknown and not equal in number"
        iL = iH = np.arange(n); rec = None
    assert len(iL), "no common receiver"
    T0, out = L['t0'], {}
    nt = int(np.floor((L['series']['num'][0][-1] - T0) / dt_out + 1e-6)) + 1; t = np.arange(nt) * dt_out
    for k in SERIES:
        if k not in L['series'] or k not in H['series']:
            continue
        s = np.zeros((L['series'][k][1].shape[0], len(iL), nt))
        for B, ix in ((L, iL), (H, iH)):
            tb, a = B['series'][k]; a = np.asarray(a, dtype=float)[:, ix]; q = (t + T0 <= tb[-1] + 1e-9)
            v = CubicSpline(tb, a, axis=-1)(np.clip(t[q] + T0, tb[0], None))
            if B is H and tb[-1] < L['series'][k][0][-1] - 2 * dt_out:
                v = v * (0.5 - 0.5 * np.cos(np.pi * np.clip((tb[-1] - T0 - t[q]) / taper, 0, 1)))
            s[..., q] += v
        out[k] = s.astype(np.float32)
    return t, out, rec

def selftest():
    """synthetic: three delayed, attenuated pulses with a 20 Hz Gabor source; different dt, lengths and receiver rows."""
    fc, sg, T0 = 7.0, 0.5, 1.02
    def full(t): u = t - 0.09; return np.where((t >= 0) & (t <= 0.18), np.exp(-(2 * np.pi * 10 * u / 2)**2) * np.cos(2 * np.pi * 10 * u), 0.0)
    def low(t):
        q = np.linspace(0, 0.18, 1801); u = t[:, None] - T0 - q; w = np.full(q.size, q[1]); w[[0, -1]] /= 2
        return (np.where(np.abs(u) <= T0, 2 * fc * np.sinc(2 * fc * u) * np.exp(-(2 * np.pi * sg * u)**2 / 2), 0) * full(q)) @ w
    x = np.array([10., 15., 20., 25., 30.]); ar = lambda x_: [(1.0, 0.5 + x_ / 100), (-0.6, 2.0 + x_ / 40), (0.3, 5.0 + x_ / 20)]
    mk = lambda fn, t, xs: np.array([[sum(a * fn(t - d) for a, d in ar(x_)) * (c + 1) for x_ in xs] for c in range(3)])
    r = lambda xs: np.column_stack([xs, 0 * xs, 0 * xs])
    tL, tH = np.arange(0, 12, 0.01), np.arange(0, 9, 0.002); xH = np.arange(10., 30.1, 2.5)
    base = dict(t0=T0, fc=fc, sigma=sg, meta={})
    L = dict(base, band='low', rec=r(x), series={'num': (tL, mk(low, tL, x))})
    H = dict(base, band='high', rec=r(xH), series={'num': (tH, mk(lambda t: full(t - T0) - low(t), tH, xH))})
    t, o, rec = merge(L, H, 0.01); ref = mk(full, t, x); e = np.abs(o['num'] - ref).max() / np.abs(ref).max()
    print(f"selftest: {len(rec)} common receivers, maximum error / peak {e:.1e}"); assert e < 2e-3 and np.allclose(rec[:, 0], x); print('OK')

if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest(); sys.exit()
    p = argparse.ArgumentParser(); p.add_argument('low'); p.add_argument('high'); p.add_argument('out'); p.add_argument('--tag', default='')
    p.add_argument('--dt-out', type=float, default=0.01); p.add_argument('--taper', type=float, default=1.0); a = p.parse_args()
    L, H = load(a.low, a.tag), load(a.high, a.tag); t, o, rec = merge(L, H, a.dt_out, a.taper)
    np.savez(a.out, t=t, **o, **({} if rec is None else dict(rec_coords=rec)), **H['meta'], band_fc=L['fc'], band_sigma=L['sigma'], band_t0=L['t0'], files=np.array([a.low, a.high]))
    print(f"{a.out}: {', '.join(o)}; {o['num'].shape[1]} receivers, {t.size} samples, dt {a.dt_out:g} s, T {t[-1]:.2f} s")
