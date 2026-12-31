"""gate3d (D7): FD traces of a RECIP / RECIPBOX run against the 3D layer-mode reference of modes3d.py.
python gate3d.py REF.npz JOBDIR|TRACES.npz --force z --fp 5 [--gam 2] [--dt DT] [--bands 8-20,8-12,12-20] [--no-tcorr] [--target 14]
JOBDIR: dg_traces.npy (nt, 3, nrec) velocities per step and a *_setup.npz with rec_coords, dt (as desk 4 modal_gx10.py); or an npz with t0 = first sample time, dt, v (nt, 3, nrec), rec (nrec, 2+).
Time dispersion of the leapfrog is removed exactly (spectrum taken at the numerical frequency, divided by the discrete source, times a Ricker of --target Hz, so that 8-20 Hz are really weighted). Prints one line per band and row, writes gate3d.json."""
import sys, glob, json, argparse, os
import numpy as np
def stf(t, fp, g): ts = .45*g/fp; s = lambda u: np.exp(-(2*np.pi*fp*u/g)**2)*np.cos(2*np.pi*fp*u); return np.where(t < 0, 0, np.where(t <= 2*ts, s(t - ts), s(ts)))
def load(p, dt):
    if p.endswith('.npz'): z = np.load(p); return z['v'], float(z['t0']), float(z['dt']), z['rec']
    q = np.load((glob.glob(p + '/fine/*_setup.npz') + glob.glob(p + '/**/*_setup.npz', recursive=True))[0], allow_pickle=True); v = np.load(p + '/dg_traces.npy'); dt = dt or float(q['dt']); return v, 2.5*dt, dt, np.asarray(q['rec_coords'], float)     # sample n is v at (n + 2.5) dt, as in band_merge.py: CHECK with a zero-offset arrival
# S: target Ricker; Sn: discrete FD source with its constant tail, which matters at 20 Hz
def measure(ref, v, t0, dt, rec, jf, fp, gam, bands, tcorr=True, target=14., win=((0, 2), (2, 6))):
    f, eps, T = ref['f'], float(ref['eps']), float(ref['T']); n = min(len(v), int((T - t0)/dt)); t = t0 + dt*np.arange(n); w = 2*np.pi*f + 1j*eps; wn = 2/dt*np.arcsin(w*dt/2) if tcorr else w
    ts = np.arange(0, 2.6/target, 1e-4); a = (np.pi*target*(ts - 1.3/target))**2; S = np.exp(1j*np.outer(w, ts)) @ ((1 - 2*a)*np.exp(-a))*1e-4; td = dt*(np.arange(int(T/dt)) + .5); Sn = np.exp(1j*np.outer(wn, td)) @ stf(td, fp, gam)*dt
    x, rows = ref['x'], ref['rows']; pick = [(k, int(np.argmin(abs(rows - r[1]))), int(np.argmin(abs(x - r[0])))) for k, r in enumerate(rec)]; pick = [(k, j, i) for k, j, i in pick if abs(rows[j] - rec[k][1]) < .1 and abs(x[i] - rec[k][0]) < .1]; assert pick, 'no common receivers'
    F = np.exp(1j*np.outer(wn, t)); tt = np.arange(0, T, .002); I = 2/T*np.exp(-1j*np.outer(tt, w)); res = []; pk = 1.3/target
    for k, j, i in pick:
        A = ref['V'][:, j, i, :, jf]*S[:, None]; B = (F @ v[:n, :, k]*dt)*(S/Sn)[:, None]; d = np.hypot(x[i] - float(ref['xs']), rows[j])
        for a, b in bands:
            rmp = lambda q: .5 - .5*np.cos(np.pi*np.clip(q, 0, 1)); W = (rmp((f - a + 2)/2)*rmp((b + 3 - f)/3))[:, None]; P, Q = (I @ (W*A)).real, (I @ (W*B)).real; ta = pk + d/2000.; e = []
            for u, z in win: m = (tt >= ta + u - .3*(u == 0)) & (tt < min(ta + z, T - .5)); e.append(float(np.sqrt(((P - Q)[m]**2).sum()/(P[m]**2).sum())))
            m = (f >= a) & (f <= b); X = (np.conj(A[m])*B[m]).sum(); la = np.abs(np.log(np.sqrt((abs(B[m])**2).sum(0)/(abs(A[m])**2).sum(0)))); g = np.angle(np.conj(A[m])*B[m]); wt = abs(A[m])**2; lag = 0. if not wt.sum() else float((g*wt*2*np.pi*f[m][:, None]).sum()/(wt*(2*np.pi*f[m][:, None])**2).sum()*1e3)
            res.append(dict(x=float(x[i]), y=float(rows[j]), band=[a, b], early=e[0], late=e[1], lnamp=la.tolist(), lag_ms=lag))
    return res
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('ref'); p.add_argument('job'); p.add_argument('--force', default='z'); p.add_argument('--fp', type=float, default=5.); p.add_argument('--gam', type=float, default=2.); p.add_argument('--dt', type=float); p.add_argument('--bands', default='8-20,8-12,12-20'); p.add_argument('--no-tcorr', action='store_true'); p.add_argument('--target', type=float, default=14.); a = p.parse_args()
    ref = np.load(a.ref); v, t0, dt, rec = load(a.job, a.dt); bands = [tuple(map(float, b.split('-'))) for b in a.bands.split(',')]; r = measure(ref, v, t0, dt, rec, 'xyz'.index(a.force), a.fp, a.gam, bands, not a.no_tcorr, a.target); json.dump(r, open('gate3d.json', 'w'))
    for b in bands:
        for y in sorted({q['y'] for q in r}):
            for nm, s in (('rock', lambda x: x < 0), ('silt', lambda x: x > 0)):
                q = [u for u in r if tuple(u['band']) == b and u['y'] == y and s(u['x'])]
                if q: g = lambda k: np.array([u[k] for u in q]); print('%g-%g Hz row y %4g %s (%d rec.): misfit early median %.1f max %.1f %%, late median %.1f max %.1f %%, |ln A| max %.2f, lag median %.2f max %.2f ms' % (*b, y, nm, len(q), 100*np.median(g('early')), 100*g('early').max(), 100*np.median(g('late')), 100*g('late').max(), max(max(u['lnamp']) for u in q), np.median(g('lag_ms')), abs(g('lag_ms')).max()))
