"""gate3d v4 (D7, D13): FD traces of a RECIP / RECIPBOX run against the 3D layer-mode reference of modes3d.py.
python gate3d.py REF.npz JOBDIR|TRACES.npz --force z --fp 5 [--gam 2] [--dt DT] [--bands 8-20,8-12,12-20] [--no-tcorr] [--target 14]
JOBDIR: dg_traces.npy (nt, 3, nrec) velocities per step and a *_setup.npz with rec_coords, dt (as desk 4 modal_gx10.py); or an npz with t0 = first sample time, dt, v (nt, 3, nrec), rec (nrec, 2+).
Time dispersion of the leapfrog is removed exactly (spectrum taken at the numerical frequency, divided by the discrete source, times a Ricker of --target Hz, so that 8-20 Hz are really weighted). Prints per band, row and side: TF envelope / phase misfits, then the rms numbers. Writes gate3d.json.
TF misfits (Kristekova et al. 2009, doi 10.1111/j.1365-246X.2009.04177.x; Morlet w0 = 6), per component, in %: EM, PM single-valued over 0-6 s after P, weighted with |Wref|^2; phase in units of pi (PM 5 % = 9 deg);
EMf, PMf: the same for each of 25 frequencies 8-20 Hz; LEM, LPM: rms of the locally normalised misfits in the late window where |Wref| > 1e-3 of its peak. Components weaker than 1e-3 of the receiver's peak are skipped.
'weak' = receivers where a component has less than 10 % of the energy norm of the strongest one (near a node of the radiation pattern); 'vector' = the three components together (errors and reference summed over them)."""
import sys, glob, json, argparse, os
import numpy as np
def stf(t, fp, g): ts = .45*g/fp; s = lambda u: np.exp(-(2*np.pi*fp*u/g)**2)*np.cos(2*np.pi*fp*u); return np.where(t < 0, 0, np.where(t <= 2*ts, s(t - ts), s(ts)))
def load(p, dt):
    if p.endswith('.npz'): z = np.load(p); return z['v'], float(z['t0']), float(z['dt']), z['rec']
    q = np.load((glob.glob(p + '/fine/*_setup.npz') + glob.glob(p + '/**/*_setup.npz', recursive=True))[0], allow_pickle=True); v = np.load(p + '/dg_traces.npy'); dt = dt or float(q['dt']); return v, .5*dt, dt, np.asarray(q['rec_coords'], float)     # sample n of dg_traces.npy is v^(n+1/2), t = (n + 1/2) dt, as band_merge.py reads it (v1, v2 had 2.5 dt by mistake: every lag 2 dt too large)
# S: target Ricker; Sn: discrete FD source with its constant tail, which matters at 20 Hz
FT = np.geomspace(8, 20, 25)
def morlet(x, dt, f=FT, w0=6.):
    """W(f, t, component) of real traces x (nt, nc); zero-padded."""
    n = 2*len(x); X = np.fft.fft(x, n, axis=0); w = 2*np.pi*np.fft.fftfreq(n, dt); return np.array([np.fft.ifft(X*(np.exp(-.5*(w0*w/(2*np.pi*q) - w0)**2)*(w > 0))[:, None], axis=0)[:len(x)] for q in f])
def tfmisfit(P, Q, dt, full, late, bands):
    """P reference, Q tested (nt, 3); full, late: masks in t."""
    U, V = morlet(P, dt), morlet(Q, dt); a = abs(U); E, H = abs(V) - a, a*np.angle(V*np.conj(U))/np.pi; pk = a[:, full].max((0, 1)); use = pk > 1e-3*pk.max(); o = {}; r = lambda x, y: np.where(use, np.sqrt(x/np.maximum(y, 1e-300)), np.nan)
    N = (a[:, full]**2).sum(1); e2, h2 = (E[:, full]**2).sum(1), (H[:, full]**2).sum(1); o['EMf'], o['PMf'] = r(e2, N).T.tolist(), r(h2, N).T.tolist(); L = (a > 1e-3*pk)*late[None, :, None]; at = np.maximum(a, 1e-300)
    for b in bands: s = (FT >= b[0] - 1e-6) & (FT <= b[1] + 1e-6); c = L[s].sum((0, 1)); o['%g-%g' % b] = dict(EM=r(e2[s].sum(0), N[s].sum(0)).tolist(), PM=r(h2[s].sum(0), N[s].sum(0)).tolist(), LEM=r(((E/at)[s]**2*L[s]).sum((0, 1)), c).tolist(), LPM=r(((H/at)[s]**2*L[s]).sum((0, 1)), c).tolist())
    for b in bands: s = (FT >= b[0] - 1e-6) & (FT <= b[1] + 1e-6); n_ = N[s].sum(0); o['%g-%g' % b].update(share=np.sqrt(n_/n_.max()).tolist(), EMv=float(np.sqrt(e2[s].sum()/n_.sum())), PMv=float(np.sqrt(h2[s].sum()/n_.sum())))
    return o
def measure(ref, v, t0, dt, rec, jf, fp, gam, bands, tcorr=True, target=14., win=((0, 2), (2, 6))):
    f, eps, T = ref['f'], float(ref['eps']), float(ref['T']); n = min(len(v), int((T - t0)/dt)); t = t0 + dt*np.arange(n); w = 2*np.pi*f + 1j*eps; wn = 2/dt*np.arcsin(w*dt/2) if tcorr else w
    ts = np.arange(0, 2.6/target, 1e-4); a = (np.pi*target*(ts - 1.3/target))**2; S = np.exp(1j*np.outer(w, ts)) @ ((1 - 2*a)*np.exp(-a))*1e-4; td = dt*(np.arange(int(T/dt)) + .5); Sn = np.exp(1j*np.outer(wn, td)) @ stf(td, fp, gam)*dt
    x, rows = ref['x'], ref['rows']; pick = [(k, int(np.argmin(abs(rows - r[1]))), int(np.argmin(abs(x - r[0])))) for k, r in enumerate(rec)]; pick = [(k, j, i) for k, j, i in pick if abs(rows[j] - rec[k][1]) < .1 and abs(x[i] - rec[k][0]) < .1]; assert pick, 'no common receivers'
    F = np.exp(1j*np.outer(wn, t)); tt = np.arange(0, T, .002); I = 2/T*np.exp(-1j*np.outer(tt, w)); res = []; pk = 1.3/target
    for k, j, i in pick:
        A = ref['V'][:, j, i, :, jf]*S[:, None]; B = (F @ v[:n, :, k]*dt)*(S/Sn)[:, None]; d = np.hypot(x[i] - float(ref['xs']), rows[j])
        rmp = lambda q: .5 - .5*np.cos(np.pi*np.clip(q, 0, 1)); W = (rmp(f - 5)*rmp((26 - f)/2))[:, None]; ta = pk + d/2000.; tf = tfmisfit((I @ (W*A)).real, (I @ (W*B)).real, .002, (tt >= ta - .3) & (tt < min(ta + 6, T - .5)), (tt >= ta + 2) & (tt < min(ta + 6, T - .5)), bands)
        for a, b in bands:
            rmp = lambda q: .5 - .5*np.cos(np.pi*np.clip(q, 0, 1)); W = (rmp((f - a + 2)/2)*rmp((b + 3 - f)/3))[:, None]; P, Q = (I @ (W*A)).real, (I @ (W*B)).real; ta = pk + d/2000.; e = []
            for u, z in win: m = (tt >= ta + u - .3*(u == 0)) & (tt < min(ta + z, T - .5)); e.append(float(np.sqrt(((P - Q)[m]**2).sum()/(P[m]**2).sum())))
            m = (f >= a) & (f <= b); X = (np.conj(A[m])*B[m]).sum(); la = np.abs(np.log(np.sqrt((abs(B[m])**2).sum(0)/(abs(A[m])**2).sum(0)))); g = np.angle(np.conj(A[m])*B[m]); wt = abs(A[m])**2; lag = 0. if not wt.sum() else float((g*wt*2*np.pi*f[m][:, None]).sum()/(wt*(2*np.pi*f[m][:, None])**2).sum()*1e3)
            res.append(dict(x=float(x[i]), y=float(rows[j]), band=[a, b], early=e[0], late=e[1], lnamp=la.tolist(), lag_ms=lag, d=float(d), **tf['%g-%g' % (a, b)], EMf=tf['EMf'], PMf=tf['PMf']))
    return res
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('ref'); p.add_argument('job'); p.add_argument('--force', default='z'); p.add_argument('--fp', type=float, default=5.); p.add_argument('--gam', type=float, default=2.); p.add_argument('--dt', type=float); p.add_argument('--bands', default='8-20,8-12,12-20'); p.add_argument('--no-tcorr', action='store_true'); p.add_argument('--target', type=float, default=14.); a = p.parse_args()
    ref = np.load(a.ref); v, t0, dt, rec = load(a.job, a.dt); bands = [tuple(map(float, b.split('-'))) for b in a.bands.split(',')]; r = measure(ref, v, t0, dt, rec, 'xyz'.index(a.force), a.fp, a.gam, bands, not a.no_tcorr, a.target); json.dump(r, open('gate3d.json', 'w'))
    pc = lambda v: 100*np.array(v, float)
    for b in bands:
        for y in sorted({q['y'] for q in r}):
            for nm, s in (('rock', lambda x: x < 0), ('silt', lambda x: x > 0)):
                q = [u for u in r if tuple(u['band']) == b and u['y'] == y and s(u['x'])]
                if not q: continue
                for c in range(3):
                    G = {k: pc([u[k][c] for u in q]) for k in ('EM', 'PM', 'LEM', 'LPM')}
                    if np.isfinite(G['EM']).any(): w = np.fmax(G['EM'], G['PM']); w = w[np.isfinite(w)]; F = [np.nanmedian(pc([u[k][c] for u in q]), 0) for k in ('EMf', 'PMf')]; print('%g-%g Hz row y %4g %s v%s (%d rec.): EM median %.1f max %.1f | PM median %.1f max %.1f | <= 5 %%: %.0f %% of rec. | late local EM %.0f PM %.0f | weak %d' % (*b, y, nm, 'xyz'[c], len(w), np.nanmedian(G['EM']), np.nanmax(G['EM']), np.nanmedian(G['PM']), np.nanmax(G['PM']), 100*np.mean(w <= 5), np.nanmedian(G['LEM']), np.nanmedian(G['LPM']), sum(u['share'][c] < .1 for u in q)) + ('' if b != bands[0] else ' | EM / PM at %s Hz: %s' % ('/'.join('%.0f' % FT[i] for i in (0, 6, 12, 18, 24)), ' '.join('%.0f/%.0f' % (F[0][i], F[1][i]) for i in (0, 6, 12, 18, 24)))))
                g = lambda k: np.array([u[k] for u in q]); w = 100*np.maximum(g('EMv'), g('PMv')); print('%g-%g Hz row y %4g %s vector (%d rec.): EM median %.1f max %.1f | PM median %.1f max %.1f | <= 5 %%: %.0f %% of rec., <= 10 %%: %.0f %%' % (*b, y, nm, len(q), 100*np.median(g('EMv')), 100*g('EMv').max(), 100*np.median(g('PMv')), 100*g('PMv').max(), 100*np.mean(w <= 5), 100*np.mean(w <= 10))); print('%g-%g Hz row y %4g %s (%d rec.): misfit early median %.1f max %.1f %%, late median %.1f max %.1f %%, |ln A| max %.2f, lag median %.2f max %.2f ms' % (*b, y, nm, len(q), 100*np.median(g('early')), 100*g('early').max(), 100*np.median(g('late')), 100*g('late').max(), max(max(u['lnamp']) for u in q), np.median(g('lag_ms')), abs(g('lag_ms')).max()))
