"""modes3d v2 (D7, D14): 3D reference seismograms of the RECIP medium for near receivers, by layer modes (modeslab.py): point forces x, y, z at the surface point (xs, 0), velocity at surface points (x, y), y >= 50 m or |x - xs| >= 50 m.
python modes3d.py run OUT.npz --xs -100 --T 8 --f1 5 --f2 26 --law Q20 --nproc 8 [--rows 100,300,600] [--x0 -400 --x1 400 --dx 20]
Far rows (y >= 1.5 km): --rows 6000 --T 40 --Ly 48e3 --kmax 0.28 --x0 -400 --x1 1400 (k_y above 0.21 / m do not reach them, D11).
--ppe 1.1 is the coarser z grid of v1 (error up to 1.2 % for a single k_y at 8.7 Hz, 0.3-0.8 % elsewhere); default 0.55: <= 0.3 %.
Saves complex velocity spectra per unit force (freq, receiver, component, force), f, eps: v(t) = 2/T Re sum_f V S(f + i eps/2pi) exp(-i 2 pi f t + eps t), S = source spectrum at the complex frequency."""
import os, sys, time, argparse
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); sys.path.insert(0, '.')
import numpy as np
from multiprocessing import Pool
from modeslab import grid, Side, green
def medium(f, law):                                              # constant Q (Q20, Q40) or Q20f in the silt, Q 100 in the rock, velocities at 1 Hz, as desk 4 modal_gx10.py
    def m(r, vp, vs, qs, qp, gs, gp): return r, r*(vp*(1 + gp))**2*(1 - 1j/qp), r*(vs*(1 + gs))**2*(1 - 1j/qs)
    L = np.log(f)/np.pi; ro = m(2500., 2000., 1000., 100., 200., L/100, L/200)
    if law == 'Q20f': qs = 20*max(f, 1)**.5; gs = (1 - f**-.5)/10/np.pi if f > 1 else L/20; return m(1900., 500., 200., qs, 2*qs, gs, gs/2), ro
    if law[0] == 'K':                                             # K20, K40: exact constant-Q law (Kjartansson 1979), phase velocity given at 1 Hz, as the FD fits use (qband.Mq); rock too
        def k(c, q): g = np.arctan(1/q)/np.pi; return c*c*np.cos(np.pi*g/2)**2*f**(2*g)*np.exp(-1j*np.pi*g)
        q = float(law[1:]); return (1900., 1900.*k(500., 2*q), 1900.*k(200., q)), (2500., 2500.*k(2000., 200.), 2500.*k(1000., 100.))
    q = dict(Q20=20., Q40=40.)[law]; return m(1900., 500., 200., q, 2*q, L/q, L/2/q), ro
PAR = np.outer([1, -1, 1], [1, -1, 1])[None]
def one(a):
    f, o = a; w = 2*np.pi*f + 1j*o['eps']; si, ro = medium(f, o['law']); g = grid(f, p=6, ppe=o.get('ppe', .55), absl=o['absl']); L = Side(g, lambda z: ro, w); R = Side(g, lambda z: si if z < 25 else ro, w)
    kR = 2*np.pi*f/180; k1, k0 = 1.6*kR + .06, 1.15*kR; k0, k1 = (min(k0, .75*o['kmax']), min(k1, o['kmax'])) if o['kmax'] else (k0, k1); dk = 2*np.pi/o['Ly']; K = (np.arange(int(k1/dk)) + .5)*dk; W = .5*(1 + np.cos(np.pi*np.clip((K - k0)/(k1 - k0), 0, 1)))*dk/(2*np.pi); u = np.zeros((len(o['rows']), len(o['x']), 3, 3), complex)
    for k, q in zip(K, W):
        G = green([L, R], [0.], k, o['xs'], o['x'])
        for j, y in enumerate(o['rows']): e = np.exp(1j*k*y); u[j] += q*(G*e + PAR*G*np.conj(e))
    return -1j*w*u, len(K)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode'); p.add_argument('out')
    for n, d in (('xs', -100.), ('T', 8.), ('f1', 5.), ('f2', 26.), ('Ly', 10e3), ('absl', 3.), ('x0', -400.), ('x1', 400.), ('dx', 20.), ('kmax', 0.), ('ppe', .55)): p.add_argument('--' + n, type=float, default=d)
    p.add_argument('--law', default='Q20'); p.add_argument('--rows', default='100,300,600'); p.add_argument('--nproc', type=int, default=os.cpu_count()); a = p.parse_args()
    x = np.arange(a.x0, a.x1 + 1e-6, a.dx); x = x[abs(x) > 1e-6]; rows = [float(q) for q in a.rows.split(',')]; fr = np.arange(int(np.ceil(a.f1*a.T)), int(a.f2*a.T) + 1)/a.T; o = dict(eps=4.6/a.T, law=a.law, absl=a.absl, Ly=a.Ly, kmax=a.kmax, ppe=a.ppe, rows=rows, x=x, xs=a.xs); t = time.time(); V = [None]*len(fr); n = 0
    with Pool(a.nproc) as P:
        for i, (v, k) in enumerate(P.imap(one, [(f, o) for f in fr])):
            V[i] = v; n += k
            if i % 10 == 9: print(f'{i + 1} of {len(fr)} frequencies, {n} k_y, {time.time() - t:.0f} s', flush=True)
    np.savez(a.out, V=np.array(V).astype(np.complex64), f=fr, eps=o['eps'], T=a.T, x=x, rows=rows, xs=a.xs, law=a.law); print('done', a.out, f'{time.time() - t:.0f} s')
