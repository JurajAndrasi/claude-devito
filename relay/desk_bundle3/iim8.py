"""iim8 -- D1b: n3c_iim with a separate x symbol (SO8 minimax, desk 4), larger blocks and a wider fit band (desk chat, 30.12.2026)."""
import numpy as np, json, os, scipy.linalg as sl
import n3c_iim as I
from scipy.optimize import brentq, least_squares
C8 = (1.216774, -0.093006, 0.014743, -0.001645); C4 = (9/8, -1/24)
CX = {'c': C8}
def sx(k, h): return (2/h)*sum(c*np.sin((m + .5)*k*h) for m, c in enumerate(CX['c']))
I.sx = sx
SX = 2*sum(abs(c) for c in C8); S1 = I.S1
FR = [8., 10., 12., 16., 20.]
KEX = {}
def kex(fr, hard=I.HARD, soft=I.SOFT, d=25.):
    """exact lowest guided P-SV mode of a layer between two half-spaces (propagator, no grid)"""
    return kideal(fr, 0.0, hard, soft, d)
def gen(m, s, w2, h):
    """eigen-decomposition of the vertical generator, discrete exponents for h > 0"""
    c = I.mat(m); r = m['rho']
    A = np.array([[0, s, 1/c['Cs'], 0], [-c['L']*s, 0, 0, 1/c['Cz']], [s*s*c['X'] - w2*r, 0, 0, s*c['L']], [0, -w2*r, -s, 0]], complex)
    q, V = np.linalg.eig(A); x = q.copy()
    if h > 0:
        x = q*h; q0 = q*h
        for _ in range(15): x = x - (2*(I.C1*np.sinh(x/2) + I.C2*np.sinh(1.5*x)) - q0)/(I.C1*np.cosh(x/2) + 3*I.C2*np.cosh(1.5*x))
        x = x/h
    return x, V
def det(k, fr, h, hard, soft, d):
    s = sx(k, h) if h > 0 else k; w2 = (2*np.pi*fr)**2; Z = np.array([1, 1, 1/(hard['rho']*hard['vs']*2*np.pi*fr), 1/(hard['rho']*hard['vs']*2*np.pi*fr)])
    x, V = gen(hard, s, w2, h); V = V*Z[:, None]; V = V/np.linalg.norm(V, axis=0); up = V[:, x.real > 0]; dn = V[:, x.real < 0]          # decaying above: exp(+x z), z < 0
    y, U = gen(soft, s, w2, h); U = U*Z[:, None]; P = (U*np.exp(y*d)) @ np.linalg.inv(U); D = np.linalg.det(np.hstack([P @ up, dn]))
    return D
def kideal(fr, h, hard=I.HARD, soft=I.SOFT, d=25.):
    """guided mode with error-free interfaces on the grid h (bulk SO4-z / CX-x dispersion only); h = 0: exact"""
    w = 2*np.pi*fr; ks = np.linspace(w/soft['vs']*1.0 - 1e-6, w/hard['vs']*1.001, 1500); sv = None
    f = []
    for k in ks:
        D = det(k, fr, h, hard, soft, d); f.append(D)
    f = np.array(f); ph = f[np.argmax(np.abs(f))]; ph = ph/abs(ph); g = (f/ph).real if np.abs((f/ph).imag).max() < np.abs((f/ph).real).max() else (f/ph).imag
    return f, ks, g
# ------------------------------------------------ larger blocks
def setrows(nN):
    """nN = 4 (3 half rows) or 6 (5 half rows)"""
    st = (nN - 1)//2; I.RN = np.arange(-st, nN - st) + I.O; I.RH = np.arange(-st, nN - 1 - st) + I.O; I.LTR = [(i, k) for i in range(nN) for k in range(nN) if abs(i - k) <= 1]
class Fit(I.Fit):
    def __init__(s, t, hard=I.HARD, soft=I.SOFT, sm=None, floor=0.5, pts=None, pw=1.0, cs=SX, wex=1.0):
        s.nN = len(I.RN); super().__init__(t, hard, soft, sm, floor)
        s.wt = (0.4/s.e)**wex*(np.array(pts) if pts is not None else 1.); s.cs = cs
        s.p0 = np.array([1. if i == k else 0. for q, hf in I.QN[:5] for i, k in I.TRI(s.nN - 1 if hf else s.nN)] + [0.]*len(I.LTR))
    def T(s, P):
        c, pen = s.mats(P); n = I.NN; tr = lambda A: np.swapaxes(A, 1, 2); G = s.G; L = c['L']; PP = len(L); LC = tr(L) @ c['Cz']; S = s.s[None, :, None, None]
        K0, K1, K2 = (np.zeros((PP, 2*n, 2*n)) for _ in range(3)); K0[:, :n, :n] = G.T @ c['Cs'] @ G; K0[:, n:, n:] = G @ c['Cz'] @ G.T
        K1[:, :n, n:] = -LC @ G.T - G.T @ c['Cs']; K1[:, n:, :n] = tr(K1[:, :n, n:]); K2[:, :n, :n] = LC @ L + c['X']; K2[:, n:, n:] = c['Cs']
        B = np.zeros((PP, 2*n, 2*n)); B[:, :n, :n] = c['Bx']; B[:, n:, n:] = c['Bz']; ii = np.arange(2*n)
        A = (B @ K0)[:, None] + S*(B @ K1)[:, None] + S**2*(B @ K2)[:, None]; rs = 1/np.abs(A[:, :, ii, ii]); A[:, :, ii, ii] -= s.w2[None, :, None]
        ro = np.arange(4, n - 4); ro = np.r_[ro, ro + n]; co = np.arange(I.O - I.J + 1, I.O + I.J); co = np.r_[co, co + n]; Ar = A[:, :, ro]*rs[:, :, ro][..., None]; d = s.d[None, :, None, :]
        M = np.concatenate([Ar[..., co], (Ar @ s.E[1][None])*d], -1); b = -(Ar @ s.E[0][None])*d; cs = np.linalg.norm(M, axis=2)
        Q, R = np.linalg.qr(M/cs[:, :, None, :]); T = (np.linalg.solve(R, np.swapaxes(Q, 2, 3) @ b)/cs[..., None])[:, :, -4:] - np.eye(4)
        C = np.linalg.cholesky(B); vp = max(s.hard['vp'], s.soft['vp'])
        for q, dd in ((0., S1**2), (s.cs, S1**2 + s.cs**2), (np.sqrt(2)*s.cs, S1**2 + 2*s.cs**2)):
            H = tr(C) @ (K0 + q*K1 + q*q*K2) @ C; pen = np.concatenate([pen, np.maximum(np.linalg.eigvalsh((H + tr(H))/2)[:, -4:]/(vp**2*dd) - 1, 0)/3], 1)
        return T, pen
    def res(s, P):
        T, pen = s.T(P); return (T*(s.wt/0.4)[None, :, None, None]).reshape(len(T), -1)/np.sqrt(len(s.e)), pen
# ------------------------------------------------ wide-band fit (module level so that worker processes can import it)
SMW = [(q*e, e, e) for e in (.12, .35, .63, .8, .95, 1.27, 1.6) for q in (.35, .72, .85, .97)]
def blk(tab, i): return {q: I.block(tab, q, i) for q, _ in I.QN}
def p0tab(tab, i): return Fit(i/tab['n'], sm=SMW).params(blk(tab, i))
def one(a):
    t, x0s, nf, floor, wex, nN = a; setrows(nN); g = Fit(t, sm=SMW, floor=floor, wex=wex); out = None
    for x0 in x0s:
        x, r, e = g.run(np.array(x0), nfev=nf)
        if out is None or r + 30*e < out[1] + 30*out[2]: out = (x, r, e)
    return out
def mktab(ts, X, n, hard=I.HARD, soft=I.SOFT):
    a, b = I.mat(hard), I.mat(soft); sc = {q: max(a[q], b[q]) for q, _ in I.QN}; sc['L'] = 1.; B = {q: [] for q, _ in I.QN}
    for t, x in zip(ts, X):
        m, _ = Fit(t, hard, soft, sm=SMW).mats(x)
        for q, hf in I.QN: r = I.RH if hf else I.RN; B[q].append((m[q][0][np.ix_(r, r)]/sc[q]).tolist())
    return dict(n=n, hard=dict(hard, **a), soft=dict(soft, **b), scale=sc, blocks=B)
def scan(tab, KE, fs, h=2.5, frs=FR):
    out = []
    for f in fs:
        m = I.build_iim(h, f, tab) if tab else I.build_A(h, f); r = []
        for fr, k0 in zip(frs, KE):
            try: r.append(600*(I.kmode(m, fr, k0*.9, k0*1.1) - k0)/(2*np.pi*fr)*1e3)
            except ValueError: r.append(np.nan)
        out.append(r)
    return np.array(out)
# ------------------------------------------------ fit with the linearised guided-mode lag of single interfaces
def roots(fr, h, d, hard=I.HARD, soft=I.SOFT, n=900):
    """largest k of a guided mode, error-free interfaces, s = k (x symbol exact)"""
    w = 2*np.pi*fr; cc = CX['c']; CX['c'] = None
    try:
        F = lambda k: detk(k, k, fr, h, hard, soft, d); ks = np.linspace(w/soft['vs']*.9995, w/hard['vs']*1.01, n); v = np.array([F(k) for k in ks]); ph = v[np.argmax(abs(v))]; ph /= abs(ph); g = (v/ph).real
        for j in np.where(np.diff(np.sign(g)) != 0)[0]:
            r = brentq(lambda k: (F(k)/ph).real, ks[j+1], ks[j], xtol=1e-13)
            if abs(r - w/soft['vs']) > 1e-5*r: return r
    finally: CX['c'] = cc
def detk(k, s, fr, h, hard, soft, d, T=None):
    w2 = (2*np.pi*fr)**2; Zs = np.sqrt(hard['rho']*hard['vs']*soft['rho']*soft['vs'])*np.sqrt(w2); Z = np.array([1, 1, 1/Zs, 1/Zs])
    x, V = gen(hard, s, w2, h); V = V*Z[:, None]; V = V/V[np.argmax(abs(V), axis=0), range(4)]; up = V[:, x.real > 0]; dn = V[:, x.real < 0]
    y, U = gen(soft, s, w2, h); U = U*Z[:, None]; P = (U*np.exp(y*d)) @ np.linalg.inv(U); T = np.eye(4) if T is None else T
    o = np.argsort(x.real[x.real > 0]); o2 = np.argsort(x.real[x.real < 0]); return np.linalg.det(np.hstack([P @ T @ up[:, o], dn[:, o2]]))
def lagsamples(frs=(8., 10., 12., 16., 20.), ds=(20., 25., 40.), h=2.5, L=600.):
    out = []
    for d in ds:
        for fr in frs:
            k = roots(fr, h, d); F = lambda kk, T=None: detk(kk, kk, fr, h, I.HARD, I.SOFT, d, T); e = 1e-5*k; F0 = F(k); dk = (F(k + e) - F(k - e))/(2*e); W = np.zeros((4, 4))
            for i in range(4):
                for j in range(4): T = np.eye(4); T[i, j] += 1e-5; T2 = np.eye(4); T2[i, j] -= 1e-5; W[i, j] = (-(F(k, T) - F(k, T2))/2e-5/dk).real*L/(2*np.pi*fr)*1e3
            out.append((k*h, 2*np.pi*fr*h/I.SOFT['vs'], W, fr, d))
    return out
GEN = [(q*e, e, e) for e in (.12, .4, .8, 1.2, 1.6) for q in (.35, .72, .97)]
class FitL(Fit):
    """residual = general transfer error (as D1) + wl * single-interface lag [ms]"""
    def __init__(s, t, LS, wl=.1, **k):
        s.nl = len(LS); super().__init__(t, sm=GEN + [(a, e, e) for a, e, *_ in LS], **k); s.WL = np.array([x[2] for x in LS]); s.wl = wl; s.ng = len(GEN)
    def lag(s, P): T, pen = s.T(P); return np.einsum('psij,sij->ps', T[:, s.ng:], s.WL)
    def res(s, P):
        T, pen = s.T(P); g = (T[:, :s.ng]*(s.wt[:s.ng]/0.4)[None, :, None, None]).reshape(len(T), -1)/np.sqrt(s.ng)
        l = np.einsum('psij,sij->ps', T[:, s.ng:], s.WL)*s.wl/np.sqrt(s.nl)*2; return np.concatenate([g, l], 1), pen
def oneL(a):
    t, x0s, nf, floor, LS, nN, wl = a; setrows(nN); g = FitL(t, LS, wl=wl, floor=floor, wex=2.5); out = None
    for x0 in x0s:
        x, r, e = g.run(np.array(x0), nfev=nf)
        if out is None or r + 30*e < out[1] + 30*out[2]: out = (x, r, e, g.lag(x)[0])
    return out
