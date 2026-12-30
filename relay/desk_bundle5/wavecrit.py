"""wavecrit -- D3: waveform criterion, vertical point force -> vz at the free surface, silt 25 m over rock, modal sum with Q (desk chat, 30.12.2026).
u(r, w) ~ sum_j res_j k_j H0^(2)(k_j r); res_j = residue of the surface Green function g(k) at the complex root k_j. Exact: propagator; grid: the same with the FD operators.
Constant Q as M (1 + i / Q), no velocity dispersion (same in both). Body waves (c > vs of the rock) are not included; modes are tapered from c 850 to 980 m/s."""
import numpy as np, scipy.special as sp, scipy.linalg as sl
import n3c_iim as I, iim8 as M8, fsmodal as F, symfs as S, fs_sym as Y
SILT, ROCK = dict(vp=500., vs=200., rho=1800.), dict(vp=2000., vs=1000., rho=2200.); D = 25.
def lossy(m, Q): z = np.sqrt(1 + 1j/Q) if Q else 1.; return dict(vp=m['vp']*z, vs=m['vs']*z, rho=m['rho'])
def g_exact(k, w, a, b, d=D):
    """uz(0) for unit tzz jump at z = 0, a rock, b silt"""
    Zs = b['rho']*abs(b['vs'])*w; Z = np.array([1, 1, 1/Zs, 1/Zs]); x, V = M8.gen(a, k, w*w, 0.); V = V*Z[:, None]; V = V/abs(V).max(0); up = V[:, np.argsort(x.real)[2:]]   # growing: must vanish
    y, U = M8.gen(b, k, w*w, 0.); U = U*Z[:, None]; P = (U*np.exp(y*d)) @ np.linalg.inv(U); W = np.linalg.inv(np.c_[V[:, np.argsort(x.real)[:2]], up])[2:] @ P      # W state(0) = 0
    s = np.linalg.solve(W[:, :2], -W[:, 3]); return s[1]
def newton(f, k, n=30):
    """root of 1/g near k and the residue of g"""
    for _ in range(n):
        e = 1e-6*abs(k); a, b, c = 1/f(k), 1/f(k + e), 1/f(k - e); d = (b - c)/(2*e); s = a/d; k = k - s
        if abs(s) < 1e-11*abs(k): break
    return k, 1/d
class Grid:
    """FD operator: surf 'afda' | 'sym', hz, SO of z (C4 | C8), x symbol SO8 minimax at hx (None: exact)"""
    def __init__(s, hz=2.5, hx=2.5, surf='afda', cz=F.C4, tab=None, Q=(20., 100.), zbot=100., p=None, fs=None, rz=None):
        s.hz, s.hx = hz, hx; a, b = lossy(ROCK, Q[1]), lossy(SILT, Q[0]); kw = dict(sym=lambda k, h: k, zbot=zbot, cz=cz, hard=a, soft=b)
        if surf == 'sym': kw.pop('cz'); f = lambda q: F.matrix_sym(q, hz, D, fs, p, tab=tab, **kw)
        else: f = lambda q: F.matrix(q, hz, D, tab=tab, **kw)
        A0, Ap, Am = f(0.), f(1e-2), f(-1e-2); s.A0, s.A1, s.A2 = A0, (Ap - Am)/2e-2, (Ap + Am - 2*A0)/2e-4; n = len(A0)//2; s.n = n; s.f = np.zeros(2*n, complex); s.r = np.zeros(2*n); s.fs, s.rs = s.f.copy(), s.r.copy()
        if surf == 'afda': s.f[n] = 352/105; s.f[n + 1] = -16/105; s.r[n] = 1
        else:                                                    # readout RZ and its transpose; last weight: h dx vx0 = h s ux0 in the modal convention
            w = fs.ops(p)[3]; rz = Y.RZ if rz is None else rz; s.r[n:n + 3] = rz[:3]; s.f[n:n + 3] = rz[:3]/w[3, :3]; s.rs[0] = hz*rz[3]; s.fs[0] = hz*rz[3]/w[2, 0]
        s.f = s.f/(b['rho']*hz); s.fs = s.fs/(b['rho']*hz)
    def sym(s, k): return k if s.hx is None else (2/s.hx)*sum(c*np.sin((m + .5)*k*s.hx) for m, c in enumerate(M8.C8))
    def dsym(s, k): return 1. if s.hx is None else sum(c*(2*m + 1)*np.cos((m + .5)*k*s.hx) for m, c in enumerate(M8.C8))
    def modes(s, w, vec=False):
        P = np.linalg.inv(s.A0 - w*w*np.eye(2*s.n)); N = 2*s.n; C = np.zeros((2*N, 2*N), complex); C[:N, :N] = -P @ s.A1; C[:N, N:] = -P @ s.A2; C[N:, :N] = np.eye(N); mu, L, R = sl.eig(C, left=True, right=True)
        with np.errstate(all='ignore'): q = 1/mu
        ok = np.where((q.real > w/980) & (q.real < w/160) & (abs(q.imag) < .12*q.real))[0]; out = []
        for j in ok:
            x = R[N:, j]; B = s.A1 + 2*q[j]*s.A2; T = s.A0 - w*w*np.eye(N) + q[j]*s.A1 + q[j]**2*s.A2; y = np.linalg.solve(T.T + 1e-9*w*w*np.eye(N), np.ones(N)); y = np.linalg.solve(T.T + 1e-9*w*w*np.eye(N), y/abs(y).max())     # left null vector
            k = q[j]
            if s.hx is not None:
                for _ in range(30): k = k - (s.sym(k) - q[j])/s.dsym(k)
            res = ((s.r + q[j]*s.rs) @ x)*(y @ (s.f + q[j]*s.fs))/(y @ B @ x)/s.dsym(k); out.append((k, res, x, q[j]) if vec else (k, res))
        return out
def exact_modes(w, Q, seeds):
    a, b = lossy(ROCK, Q[1]), lossy(SILT, Q[0]); out = []
    for k0, _ in seeds:
        k, r = newton(lambda k: g_exact(k, w, a, b), k0)
        if abs(k/k0 - 1) < .05 and all(abs(k/x[0] - 1) > 1e-6 for x in out): out.append((k, r))
    return out
def spec(ms, w, rs):
    u = np.zeros(len(rs), complex)
    for k, r in ms: c = w/k.real; t = .5 + .5*np.cos(np.pi*np.clip((c - 850)/130, 0, 1)); u += t*r*k*sp.hankel2(0, (k.real - 1j*abs(k.imag))*rs)
    return u

def zmap(prof, nz):
    """prof(zeta index) -> local spacing dz/dxi [m]; returns z and spacing at half planes (j) and nodes (j + 1/2), as z_stretch (metric = exact derivative)"""
    x = np.linspace(0, nz + 1, 200*(nz + 1) + 1); sp_ = prof(x); z = np.r_[0, np.cumsum((sp_[1:] + sp_[:-1])/2*np.diff(x))]; at = lambda q: (np.interp(q, x, z), prof(q)); return at(np.arange(nz)*1.), at(np.arange(nz) + .5)
def ramp(h0, h1, i0, growth):
    """h0 up to index i0, then the smooth geometric ramp of z_stretch to h1 (max relative growth per cell = growth)"""
    L = abs(np.log(h1/h0))*np.pi/(2*growth); return lambda q: h0*(h1/h0)**((1 - np.cos(np.pi*np.clip((np.asarray(q, float) - i0)/L, 0, 1)))/2), L
def matrix_z(k, zh, zn, d, a, b, cz=F.C4, tab=None, Q=(None, None), xi=None):
    """W-AFDA operator on a stretched z grid, scheme A with the local cell (a rock below d, b silt)"""
    (zh, sh), (zn, sn) = zh, zn; N = len(zh); Dt, Dx, d0, Dh = F.ops(N, 1., cz); mu = lambda m: m['rho']*m['vs']**2; Pm = lambda m: m['rho']*m['vp']**2; av = lambda x, y, f: x + (y - x)*f
    fn, fh = np.clip((d - zn + sn/2)/sn, 0, 1), np.clip((d - zh + sh/2)/sh, 0, 1); P = 1/av(1/Pm(a), 1/Pm(b), fn); la = P - 2/av(1/mu(a), 1/mu(b), fn); Cs = 1/av(1/mu(a), 1/mu(b), fh); bx = 1/av(a['rho'], b['rho'], fn); bz = 1/av(a['rho'], b['rho'], fh)
    E, Z = np.eye(N), np.zeros((N, N)); ez = np.hstack([Z, Dh/sn[:, None]]); ex = np.hstack([k*E, Z]); es = np.hstack([Dx/sh[:, None], -k*E]); es[1, N] += k*d0[1]; es[0] = 0; c = lambda v, m: v[:, None]*m
    if tab is not None:                                          # base blocks (base at grid index xi, uniform spacing there); loss as D^1/2 C D^1/2
        m = F.medium(N, 1., xi, tab, hard=ROCK, soft=SILT); qn, qh = (np.sqrt(np.where(z < d - 1e-6, 1 + 1j/Q[0] if Q[0] else 1., 1 + 1j/Q[1] if Q[1] else 1.)) for z in (zn, zh)); w = lambda C, q: q[:, None]*C*q[None]
        Cz, X, Cb = w(m['Cz'], qn), w(m['X'], qn), w(m['Cs'], qh); L = m['L']*qn[None]/qn[:, None]; tz = Cz @ (ez + L @ ex); tx = L.T @ tz + X @ ex; ts = Cb @ es
        return -np.vstack([m['Bx'] @ (-k*tx + Dh/sn[:, None] @ ts), m['Bz'] @ (k*ts + Dt/sh[:, None] @ tz)])
    tz = c(P, ez) + c(la, ex); tx = c(P, ex) + c(la, ez); ts = c(Cs, es); return -np.vstack([c(bx, -k*tx + Dh/sn[:, None] @ ts), c(bz, k*ts + Dt/sh[:, None] @ tz)])
class GridZ(Grid):
    def __init__(s, prof, nz, hx=2.5, Q=(20., 100.), cz=F.C4, tab=None):
        s.hx = hx; a, b = lossy(ROCK, Q[1]), lossy(SILT, Q[0]); zh, zn = zmap(prof, nz); s.zh, s.zn = zh, zn; g = np.linspace(0, nz - 1, 100*nz); s.xi = xi = round(float(np.interp(D, np.interp(g, np.r_[np.arange(nz), np.arange(nz) + .5][np.argsort(np.r_[np.arange(nz), np.arange(nz) + .5])], np.sort(np.r_[zh[0], zn[0]])), g))*24)/24; f = lambda k: matrix_z(k, zh, zn, D, a, b, cz, tab, Q, xi); A0, Ap, Am = f(0.), f(1e-2), f(-1e-2); s.A0, s.A1, s.A2 = A0, (Ap - Am)/2e-2, (Ap + Am - 2*A0)/2e-4
        n = nz; s.n = n; s.f = np.zeros(2*n, complex); s.r = np.zeros(2*n); s.fs, s.rs = s.f.copy(), s.r.copy(); h0 = float(zh[1][0]); s.f[n] = 352/105; s.f[n + 1] = -16/105; s.r[n] = 1; s.f = s.f/(b['rho']*h0)
