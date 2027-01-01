"""modes3d v4 (D7, D14): 3D reference seismograms of the RECIP medium for near receivers, by layer modes (modeslab.py): point forces x, y, z at the surface point (xs, 0), velocity at surface points (x, y), y >= 50 m or |x - xs| >= 50 m.
python modes3d.py run OUT.npz --xs -100 --T 8 --f1 5 --f2 26 --law K20 --nproc 8 [--rows 100,300,600] [--x0 -400 --x1 400 --dx 20]
Far rows (y >= 1.5 km): --rows 6000 --T 40 --Ly 48e3 --kmax 0.28 --x0 -400 --x1 1400 (k_y above 0.21 / m do not reach them, D11).
--ppe 0.55: error of a single k_y <= 0.1 % at 8-20 Hz, 0.2 % at 25 Hz.
--grad 1: also the horizontal gradients of the surface velocity, G[freq, row, x, component, direction x | y, force] (x by differences over +- 0.1 m, y exact), for rotation and strain rates (gate3d.py --q rot | strain).
v4: moduli at the complex frequency f + i eps/2pi (v1-v3 took the real one: silt waves too weak by exp(-eps t / pi Q), 2.7 % after 600 m at T 8; found by desk 4), one depth grid for the whole run, stronger absorber (amp 12).
Saves complex velocity spectra per unit force (freq, receiver, component, force), f, eps: v(t) = 2/T Re sum_f V S(f + i eps/2pi) exp(-i 2 pi f t + eps t), S = source spectrum at the complex frequency."""
import os, sys, time, argparse
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); sys.path.insert(0, '.')
import numpy as np
from multiprocessing import Pool
from modeslab import grid, Side, green
def medium(f, law):                                              # constant Q (Q20, Q40) or Q20f in the silt, Q 100 in the rock, velocities at 1 Hz, as desk 4 modal_gx10.py
    def m(r, vp, vs, qs, qp, gs, gp): return r, r*(vp*(1 + gp))**2*(1 - 1j/qp), r*(vs*(1 + gs))**2*(1 - 1j/qs)
    L = np.log(f)/np.pi; ro = m(2500., 2000., 1000., 100., 200., L/100, L/200)
    if law == 'Q20f': b = np.real(f) > 1; qs = 20*f**.5 if b else 20; gs = (1 - f**-.5)/10/np.pi if b else L/20; return m(1900., 500., 200., qs, 2*qs, gs, gs/2), ro
    if law[0] == 'K':                                             # K20, K40: exact constant-Q law (Kjartansson 1979), phase velocity given at 1 Hz, as the FD fits use (qband.Mq); rock too
        def k(c, q): g = np.arctan(1/q)/np.pi; return c*c*np.cos(np.pi*g/2)**2*f**(2*g)*np.exp(-1j*np.pi*g)
        q = float(law[1:]); return (1900., 1900.*k(500., 2*q), 1900.*k(200., q)), (2500., 2500.*k(2000., 200.), 2500.*k(1000., 100.))
    q = dict(Q20=20., Q40=40.)[law]; return m(1900., 500., 200., q, 2*q, L/q, L/2/q), ro
def sides(f, eps, law, ppe=.55, absl=3., fmax=26., p=6):           # rock, silt over rock; number of elements fixed by fmax, sizes change smoothly with f
    w = 2*np.pi*f + 1j*eps; si, ro = medium(f + 1j*eps/(2*np.pi), law); n = int(np.ceil(25*fmax/200/ppe - 1e-9)); h = 25/n; lr = 1000./f; D = max(lr, 40.); m = int(np.ceil(3.3/ppe)); a, b = 1., 9.
    for _ in range(60): r = (a + b)/2; a, b = (r, b) if h*sum(r**q for q in range(1, m + 1)) < D else (a, r)
    e = np.r_[np.linspace(0, 25, n + 1), 25 + np.cumsum(h*r**np.arange(1, m + 1))*D/(h*sum(r**q for q in range(1, m + 1)))]; zp = e[-1]; na = int(np.ceil(absl/.6)); g = (np.r_[e, zp + absl*lr*np.arange(1, na + 1)/na], zp, absl*lr, p, 12.)
    return [Side(g, lambda z: ro, w), Side(g, lambda z: si if z < 25 else ro, w)]
PAR = np.outer([1, -1, 1], [1, -1, 1])[None]
def one(a):
    f, o = a; w = 2*np.pi*f + 1j*o['eps']; L, R = sides(f, o['eps'], o['law'], o.get('ppe', .55), o['absl'], o.get('fmax', 26.))
    kR = 2*np.pi*f/180; k1, k0 = 1.6*kR + .06, 1.15*kR; k0, k1 = (min(k0, .75*o['kmax']), min(k1, o['kmax'])) if o['kmax'] else (k0, k1); dk = 2*np.pi/o['Ly']; K = (np.arange(int(k1/dk)) + .5)*dk; W = .5*(1 + np.cos(np.pi*np.clip((K - k0)/(k1 - k0), 0, 1)))*dk/(2*np.pi); gr = o.get('grad', 0); X = np.asarray(o['x'], float); nx = len(X); X = np.sort(np.r_[X, X - .1, X + .1]) if gr else X; u = np.zeros((len(o['rows']), len(X), 3, 3), complex); uy = np.zeros_like(u)
    for k, q in zip(K, W):
        G = green([L, R], [0.], k, o['xs'], X)
        for j, y in enumerate(o['rows']): e = np.exp(1j*k*y); a_, b_ = q*G*e, q*PAR*G*np.conj(e); u[j] += a_ + b_; uy[j] += 1j*k*(a_ - b_)
    u = -1j*w*u
    return (np.stack([u[:, 1::3], (u[:, 2::3] - u[:, 0::3])/.2, -1j*w*uy[:, 1::3]], -1) if gr else u), len(K)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode'); p.add_argument('out')
    for n, d in (('xs', -100.), ('T', 8.), ('f1', 5.), ('f2', 26.), ('Ly', 10e3), ('absl', 3.), ('x0', -400.), ('x1', 400.), ('dx', 20.), ('kmax', 0.), ('ppe', .55), ('grad', 0)): p.add_argument('--' + n, type=float, default=d)
    p.add_argument('--law', default='K20'); p.add_argument('--rows', default='100,300,600'); p.add_argument('--nproc', type=int, default=os.cpu_count()); a = p.parse_args()
    x = np.arange(a.x0, a.x1 + 1e-6, a.dx); x = x[abs(x) > 1e-6]; rows = [float(q) for q in a.rows.split(',')]; fr = np.arange(int(np.ceil(a.f1*a.T)), int(a.f2*a.T) + 1)/a.T; o = dict(eps=4.6/a.T, law=a.law, fmax=a.f2, absl=a.absl, Ly=a.Ly, kmax=a.kmax, ppe=a.ppe, grad=int(a.grad), rows=rows, x=x, xs=a.xs); t = time.time(); V = [None]*len(fr); n = 0
    with Pool(a.nproc) as P:
        for i, (v, k) in enumerate(P.imap(one, [(f, o) for f in fr])):
            V[i] = v; n += k
            if i % 10 == 9: print(f'{i + 1} of {len(fr)} frequencies, {n} k_y, {time.time() - t:.0f} s', flush=True)
    V = np.array(V).astype(np.complex64); ex = dict(G=np.moveaxis(V[..., 1:], -1, -2)) if a.grad else {}; V = V[..., 0] if a.grad else V
    np.savez(a.out, V=V, **ex, f=fr, eps=o['eps'], T=a.T, x=x, rows=rows, xs=a.xs, law=a.law); print('done', a.out, f'{time.time() - t:.0f} s')
