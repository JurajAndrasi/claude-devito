"""modeslab -- D10: layer modes in z (Gauss-Lobatto elements + stretched absorber), exact in x and y, vertical walls, independent of desk 4's modal code. Displacement ~ exp(i kx x + i ky y - i w t).
Side(layers per element) -> modes; chain([side0, side1, ...], x walls) -> Green's functions of surface forces for any number of walls (staircase for a dipping contact)."""
import numpy as np, scipy.linalg as sl
from numpy.polynomial import legendre as Lg
def gll(N):
    c = np.zeros(N + 1); c[N] = 1; x = np.r_[-1, np.sort(Lg.legroots(Lg.legder(c)).real), 1]; P = Lg.legval(x, c); w = 2/(N*(N + 1)*P**2)
    D = np.array([[P[i]/P[j]/(x[i] - x[j]) if i != j else 0 for j in range(N + 1)] for i in range(N + 1)]); D[0, 0] = -N*(N + 1)/4; D[N, N] = N*(N + 1)/4; return x, w, D
def grid(f, cuts=(0., 25.), cs=200., cr=1000., p=8, ppe=1.1, phys=1., absl=3., amp=6.):
    """element edges: cuts = levels that must be element edges (silt part), then rock, then absorber (absl rock S wavelengths)"""
    e = [cuts[0]]
    for a, b in zip(cuts[:-1], cuts[1:]): n = int(np.ceil((b - a)*f/cs/ppe)); e += list(np.linspace(a, b, n + 1)[1:])
    lr = cr/f; h = e[-1] - e[-2]; top = e[-1] + max(phys*lr, 40.)
    while e[-1] < top: h = min(2*h, ppe*lr*.8); e.append(e[-1] + h)
    zp = e[-1]; L = absl*lr; n = int(np.ceil(absl/.6)); e += list(zp + L*np.arange(1, n + 1)/n); return np.array(e), zp, L, p, amp
class Side:
    def __init__(s, g, med, w):                                  # med(zmid) -> (rho, P, mu) complex, effective for this frequency
        e, zp, L, p, amp = g; x, wq, D = gll(p); n = (len(e) - 1)*p + 1; A = {q: np.zeros((n, n), complex) for q in ('MP', 'Ml', 'Mm', 'Mr', 'KP', 'Km', 'QlD', 'QmD')}; s.z = np.zeros(n)
        for i in range(len(e) - 1):
            J = (e[i + 1] - e[i])/2; z = e[i] + (x + 1)*J; st = 1 + (1 + 1j)*amp*np.clip((z - zp)/L, 0, None)**2; r, P, m = med((e[i] + e[i + 1])/2); l = P - 2*m; q = slice(i*p, i*p + p + 1); s.z[q] = z; W = wq*J*st; d = D/J/st[:, None]
            for nm, c in (('MP', P), ('Ml', l), ('Mm', m), ('Mr', r)): A[nm][q, q] += np.diag(c*W)
            for nm, c in (('KP', P), ('Km', m)): A[nm][q, q] += c*d.T @ (W[:, None]*d)
            for nm, c in (('QlD', l), ('QmD', m)): A[nm][q, q] += c*W[:, None]*d
        s.n = n; s.__dict__.update(A); w2 = w*w; B = s.QlD - s.QmD.T; Cx, Cz = s.Km - w2*s.Mr, s.KP - w2*s.Mr; Z = np.zeros((n, n))          # (ux, i uz): K = k^2 A + k B + C
        a1, a2 = 1/np.diag(s.MP), 1/np.diag(s.Mm); H = -np.block([[a1[:, None]*Cx, a1[:, None]*B], [-a2[:, None]*(B.T @ (a1[:, None]*Cx)), a2[:, None]*(Cz - B.T @ (a1[:, None]*B))]])
        k2, V = sl.eig(H); s.k = np.sqrt(k2); s.k[s.k.imag < 0] *= -1; s.u, s.q = V[:n], V[n:]/s.k; h2, s.v = sl.eig(-a2[:, None]*Cx); s.kh = np.sqrt(h2); s.kh[s.kh.imag < 0] *= -1
    def modes(s, ky, sg):                                        # displacement and nodal traction (on a plane x = const) of the waves going to sg*x
        def kx(k): q = np.sqrt(k*k - ky*ky + 0j); return sg*np.where(q.imag < 0, -q, q)
        a, b = kx(s.k), kx(s.kh); ux = np.hstack([s.u*a/s.k, -s.v*ky/s.kh]); uy = np.hstack([s.u*ky/s.k, s.v*b/s.kh]); uz = np.hstack([1j*s.q, 0*s.v]); K = np.r_[a, b]; dg = lambda M: np.diag(M)[:, None]
        U = np.vstack([ux, uy, uz]); T = np.vstack([1j*dg(s.MP)*ux*K + 1j*ky*dg(s.Ml)*uy + s.QlD @ uz, 1j*dg(s.Mm)*(uy*K + ky*ux), s.QmD @ ux + 1j*dg(s.Mm)*uz*K]); c = np.linalg.norm(U, axis=0); return U/c, T/c, K
def imp(U, T): return np.linalg.solve(U.T, T.T).T
def green(sides, walls, ky, xs, xr, jf=(0, 1, 2)):
    """sides[i] between walls[i-1] and walls[i]; surface forces at xs, displacement at the surface points xr -> (len(xr), 3, len(jf))"""
    ns = len(sides); w = np.r_[-np.inf, walls, np.inf]; m = int(np.searchsorted(walls, xs, side='right')); n = sides[0].n; s = [0, n, 2*n]; F = np.zeros((3*n, len(jf)), complex); F[[s[j] for j in jf], range(len(jf))] = 1; out = np.zeros((len(xr), 3, len(jf)), complex)
    P = [q.modes(ky, 1) for q in sides]; M = [q.modes(ky, -1) for q in sides]; SR = [None]*ns; SL = [None]*ns; RR = [None]*ns; RL = [None]*ns; SR[-1] = imp(*P[-1][:2]); SL[0] = imp(*M[0][:2])
    for i in range(ns - 2, m - 1, -1):                           # reflection at the right wall of slab i (amplitudes referred to that wall), then the impedance seen from its left end
        (Up, Tp, Kp), (Um, Tm, Km) = P[i], M[i]; S = SR[i + 1]; RR[i] = np.linalg.solve(Tm - S @ Um, S @ Up - Tp)
        if i > m: d = w[i + 1] - w[i]; a = np.exp(1j*Kp*d); b = np.exp(-1j*Km*d); X = RR[i]*a; SR[i] = imp(Up + (Um*b) @ X, Tp + (Tm*b) @ X)
    for i in range(1, m + 1):
        (Up, Tp, Kp), (Um, Tm, Km) = P[i], M[i]; S = SL[i - 1]; RL[i] = np.linalg.solve(Tp - S @ Up, S @ Um - Tm)
        if i < m: d = w[i + 1] - w[i]; a = np.exp(1j*Kp*d); b = np.exp(-1j*Km*d); X = RL[i]*b; SL[i] = imp(Um + (Up*a) @ X, Tm + (Tp*a) @ X)
    (Up, Tp, Kp), (Um, Tm, Km) = P[m], M[m]; S1, S2 = imp(Up, Tp), imp(Um, Tm); u0 = np.linalg.solve(S2 - S1, F); a0, b0 = np.linalg.solve(Up, u0), np.linalg.solve(Um, u0)      # free waves of the source
    N = len(Kp); I = np.eye(N); er = np.exp(1j*Kp*(w[m + 1] - xs)) if m < ns - 1 else None; el = np.exp(1j*Km*(w[m] - xs)) if m > 0 else None; dw = w[m + 1] - w[m]; aR = a0; bL = b0       # amplitudes at the walls
    if m < ns - 1 and m > 0:
        Rr, Rl = RR[m], RL[m]; ea, eb = np.exp(1j*Kp*dw), np.exp(-1j*Km*dw); A_ = er[:, None]*a0; B_ = el[:, None]*b0; At = np.linalg.solve(I - (ea[:, None]*Rl) @ (eb[:, None]*Rr), A_ + ea[:, None]*(Rl @ B_)); cb = Rr @ At; Bt = B_ + eb[:, None]*cb; ca = Rl @ Bt
    elif m < ns - 1: At = er[:, None]*a0; cb = RR[m] @ At; ca = None
    elif m > 0: Bt = el[:, None]*b0; ca = RL[m] @ Bt; cb = None
    else: ca = cb = None
    amp = {}                                                     # waves in the other slabs, marching outwards
    if m < ns - 1:
        u = (Up @ At + Um @ cb)
        for i in range(m + 1, ns):
            (U1, _, K1), (U2, _, K2) = P[i], M[i]
            if i == ns - 1: amp[i] = (np.linalg.solve(U1, u), None)
            else: d = w[i + 1] - w[i]; X = RR[i]*np.exp(1j*K1*d); A = np.linalg.solve(U1 + (U2*np.exp(-1j*K2*d)) @ X, u); amp[i] = (A, X @ A); u = (U1*np.exp(1j*K1*d)) @ A + U2 @ (X @ A)
    if m > 0:
        u = (Um @ Bt + Up @ ca)
        for i in range(m - 1, -1, -1):
            (U1, _, K1), (U2, _, K2) = P[i], M[i]
            if i == 0: amp[i] = (None, np.linalg.solve(U2, u))
            else: d = w[i + 1] - w[i]; X = RL[i]*np.exp(-1j*K2*d); B = np.linalg.solve(U2 + (U1*np.exp(1j*K1*d)) @ X, u); amp[i] = (X @ B, B); u = (U2*np.exp(-1j*K2*d)) @ B + U1 @ (X @ B)
    for r, x in enumerate(xr):
        i = int(np.searchsorted(walls, x, side='right')); g = 0
        if i == m:
            g = (Up[s]*np.exp(1j*Kp*(x - xs))) @ a0 if x >= xs else (Um[s]*np.exp(1j*Km*(x - xs))) @ b0
            if cb is not None: g = g + (Um[s]*np.exp(1j*Km*(x - w[m + 1]))) @ cb
            if ca is not None: g = g + (Up[s]*np.exp(1j*Kp*(x - w[m]))) @ ca
        else:
            (U1, _, K1), (U2, _, K2) = P[i], M[i]; A, B = amp[i]
            if A is not None: g = g + (U1[s]*np.exp(1j*K1*(x - w[i]))) @ A
            if B is not None: g = g + (U2[s]*np.exp(1j*K2*(x - w[i + 1]))) @ B
        out[r] = g
    return out
