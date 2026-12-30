"""fsmodal -- D2: modal P-SV tool, soft layer under the W-AFDA free surface over a half-space (desk chat, 30.12.2026).
Grid as the main code: z = 0 on a half plane; uz, txz at z = j h; ux, txx, tzz at z = (j + 1/2) h. txz(0) = tzz(0) = 0.
AFDA rows (exact to degree 4, solved here): #1 dz tzz at 0, #2 dz txz / dz uz at h/2, #3 dz ux at h with ux'(0) = -dx uz(0), #4 dz tzz at h.
x is spectral with the SO8 minimax symbol (iim8.sx) or exact. Operators act on (ux, uz); not symmetric because of the AFDA rows."""
import numpy as np, scipy.linalg as sl
from scipy.optimize import brentq
import n3c_iim as I, iim8 as M8
C4 = (9/8, -1/24); C8 = M8.C8
def fdw(x0, pts, dpts=()):
    """weights of f'(x0) from values at pts and derivatives at dpts, exact for polynomials up to len - 1"""
    n = len(pts) + len(dpts); A = np.zeros((n, n)); b = np.zeros(n)
    for p in range(n):
        A[p, :len(pts)] = np.asarray(pts, float)**p; A[p, len(pts):] = [p*d**(p - 1) if p else 0. for d in dpts]; b[p] = p*x0**(p - 1) if p else 0.
    return np.linalg.solve(A, b)
def ops(N, h, cz=C4):
    """Dt: tzz nodes -> halves, Dx: ux nodes -> halves, dx0: factor of ux'(0), Dh: halves -> nodes. cz used where it fits, SO4 / AFDA above"""
    Dt, Dx, Dh, d0 = np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, N)), np.zeros(N); nd = np.arange(4) + .5; hf = np.arange(5.)
    def st(j, lo, M):                                           # interior row j: M[j, lo + ...]; widest stencil that fits
        c = cz if j >= len(cz) + lo - 1 + (lo == 0) else C4
        for m, w in enumerate(c):
            for col, s in ((j + m + (1 - lo), 1), (j - m - lo, -1)):
                if 0 <= col < N: M[j, col] += s*w/h
    for j in range(N):
        if j >= 1: st(j, 0, Dh)
        if j >= 2: st(j, 1, Dt); st(j, 1, Dx)
    w1 = fdw(0., np.r_[0., nd]); w4 = fdw(1., np.r_[0., nd]); Dt[0, :4] = w1[1:]/h; Dt[1, :4] = w4[1:]/h
    Dh[0, :5] = fdw(.5, hf)/h; w3 = fdw(1., nd, (0.,)); Dx[1, :4] = w3[:4]/h; d0[1] = w3[4]
    return Dt, Dx, d0, Dh
def medium(N, h, d, tab=None, hard=I.HARD, soft=I.SOFT, scheme='A'):
    """soft above hard, base at depth d. tab: row blocks (mirror of the hard-above-soft table)"""
    zn = (np.arange(N) + .5)*h; zh = np.arange(N)*h; a, b = I.mat(hard), I.mat(soft); mu = lambda m: m['rho']*m['vs']**2; fr = lambda z: np.clip((d - z + h/2)/h, 0, 1)
    av = lambda x, y, z: x + (y - x)*fr(z)                       # x hard, y soft
    if tab is None:
        P = 1/av(1/a['Cz'], 1/b['Cz'], zn); mn = 1/av(1/mu(hard), 1/mu(soft), zn); la = P - 2*mn
        q = dict(Bx=1/av(hard['rho'], soft['rho'], zn), Bz=1/av(hard['rho'], soft['rho'], zh), Cz=P, Cs=1/av(1/mu(hard), 1/mu(soft), zh), X=P - la**2/P, L=la/P); return {k: np.diag(v) for k, v in q.items()}
    c = {}; r = d/h - .5; k0 = int(np.floor(r + 1e-6)); n = tab['n']; i = int(round(max(r - k0, 0)*n)); k0, i = (k0 + 1, 0) if i == n else (k0, i); S = 1 if i else 0; it = n - i if i else 0
    for q, half in I.QN:
        z = zh if half else zn; C = np.diag(np.where(z < d, b[q], a[q])); B = I.block(tab, q, it); st = (len(B) - 1)//2; j = np.arange(len(B)) - st
        rows = k0 + S - half - j + half                          # node index j <-> z = (j + 1/2) h, half index j <-> z = j h: half row k0 + 1/2 has index k0 + 1
        C[np.ix_(rows, rows)] = B; c[q] = C
    return c
def matrix(k, h, d, tab=None, cz=C4, zbot=60., c=None, sym=None, **kw):
    N = int(round((d + zbot)/h)); s = (sym or M8.sx)(k, h); Dt, Dx, d0, Dh = ops(N, h, cz); c = c or medium(N, h, d, tab, **kw); E, Z = np.eye(N), np.zeros((N, N))
    ez = np.hstack([Z, Dh]); ex = np.hstack([s*E, Z]); es = np.hstack([Dx, -s*E]); es[1, N] += s*d0[1]; es[0] = 0      # txz(0) = 0, ux'(0) = s uz(0)
    tz = c['Cz'] @ (ez + c['L'] @ ex); tx = c['L'].T @ tz + c['X'] @ ex; ts = c['Cs'] @ es; ts[0] = 0
    return -np.vstack([c['Bx'] @ (-s*tx + Dh @ ts), c['Bz'] @ (s*ts + Dt @ tz)])
def exact(fr, d, hard=I.HARD, soft=I.SOFT, n=4000):
    """all trapped modes k (c < vs of the half-space) at frequency fr, no grid"""
    w = 2*np.pi*fr; w2 = w*w; Zs = soft['rho']*soft['vs']*w; Z = np.array([1, 1, 1/Zs, 1/Zs])
    def F(k):
        x, V = M8.gen(hard, k, w2, 0.); V = V*Z[:, None]; V = V/V[np.argmax(abs(V), axis=0), range(4)]; dn = V[:, np.argsort(x.real)[:2]]
        y, U = M8.gen(soft, k, w2, 0.); U = U*Z[:, None]; P = (U*np.exp(y*d)) @ np.linalg.inv(U); return np.linalg.det(np.hstack([P[:, :2], dn]))
    ks = np.linspace(w/soft['vs']*1.25, w/hard['vs']*1.003, n); v = np.array([F(k) for k in ks]); ph = v[np.argmax(abs(v))]; ph /= abs(ph); g = (v/ph).real; r = []
    for j in np.where(np.diff(np.sign(g)) != 0)[0]:
        a = brentq(lambda k: (F(k)/ph).real, ks[j + 1], ks[j], xtol=1e-12)
        if all(abs(a - w/c) > 1e-5*a for c in (soft['vs'], soft['vp'], hard['vs'])): r.append(a)
    return np.array(r)
def lag(k0, fr, h, d, L=600., span=.12, **kw):
    """lag [ms] over L of the grid mode belonging to the exact mode k0: follow the eigenvalue nearest to fr"""
    f = lambda k: (lambda e: e[np.argmin(abs(e - fr))] - fr)(np.sqrt(np.maximum(np.linalg.eigvals(matrix(k, h, d, **kw)).real, 0))/2/np.pi)
    a, b = k0*.9995, k0*1.0005; fa, fb = f(a), f(b)
    for _ in range(20):
        if fb == fa: return np.nan
        c = b - fb*(b - a)/(fb - fa); c = min(max(c, k0*(1 - span)), k0*(1 + span)); a, fa, b = b, fb, c; fb = f(b)
        if abs(fb) < 1e-8: return L*(b - k0)/(2*np.pi*fr)*1e3
    return np.nan
def matrix_sym(k, h, d, fs, p, tab=None, zbot=60., sym=None, c=None, **kw):
    """as matrix, with the fitted symmetric surface (symfs) in place of the W-AFDA rows"""
    import symfs as S
    N = int(round((d + zbot)/h)); s = (sym or M8.sx)(k, h); n0, b0 = fs.NN, fs.B0
    try: fs.NN = N; fs.B0 = S.base(N, fs.cz); Gz, Gx, Q, w = fs.ops(p)
    finally: fs.NN, fs.B0 = n0, b0
    c = c or medium(N, h, d, tab, **kw); E, Z = np.eye(N), np.zeros((N, N)); ez = np.hstack([Z, Gz/h]); ex = np.hstack([s*E, Z]); es = np.hstack([Gx/h, -s*Q])
    q = np.sqrt(w[0])[:, None]; qh = np.sqrt(w[1])[:, None]; b = np.sqrt(np.r_[w[2], w[3]]); ez, ex, es = q*ez, q*ex, qh*es          # weights are 1 on the block rows
    tz = c['Cz'] @ (ez + c['L'] @ ex); tx = c['L'].T @ tz + c['X'] @ ex; K = ez.T @ tz + ex.T @ tx + es.T @ (c['Cs'] @ es); B = np.zeros((2*N, 2*N)); B[:N, :N] = c['Bx']; B[N:, N:] = c['Bz']
    return (B/b[:, None]/b[None]) @ K
def lagf(fun, k0, fr, L=600., span=.12):
    f = lambda k: (lambda e: e[np.argmin(abs(e - fr))] - fr)(np.sqrt(np.maximum(np.linalg.eigvals(fun(k)).real, 0))/2/np.pi)
    a, b = k0*.9995, k0*1.0005; fa, fb = f(a), f(b)
    for _ in range(25):
        if fb == fa: return np.nan
        c = min(max(b - fb*(b - a)/(fb - fa), k0*(1 - span)), k0*(1 + span)); a, fa, b = b, fb, c; fb = f(b)
        if abs(fb) < 1e-8: return L*(b - k0)/(2*np.pi*fr)*1e3
    return np.nan
