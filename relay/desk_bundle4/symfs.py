"""symfs -- symmetric free surface for the staggered P-SV grid, fitted (desk chat D2, 30.12.2026).
Surface z = 0 on a half plane: uz_j, txz_j at j h (txz_0 = 0 is dropped), ux_j, txx_j, tzz_j at (j + 1/2) h. Strains on the first rows:
 ezz_j = sum Gz[j,m] uz_m / h (j < 3), exz_j = sum Gx[j,m] ux_m / h + sum N[j,m] dx uz_m (1 <= j <= 3), exx_j = dx ux_j; stresses pointwise with the local moduli;
 velocities by the exact transpose with weights: rho wx vx' = dx(wn txx) - Gx^T(wh txz)/h, rho wz vz' = N^T dx(wh txz) - Gz^T(wn tzz)/h.
Energy = 1/2 sum(rho w v^2) + 1/2 sum(wn e:C:e + wh mu exz^2) is conserved for any medium (also laterally varying) and any weights > 0 -> omega^2 real, >= 0."""
import numpy as np
from scipy.optimize import least_squares
import n3c_iim as I, iim8 as M8
C4 = (9/8, -1/24); SM = I.SOFT
def base(NN, cz=C4):
    Gz, Gx, Q = np.zeros((NN, NN)), np.zeros((NN, NN)), np.eye(NN)
    for j in range(NN):
        for m, w in enumerate(cz):
            for M, a, b in ((Gz, j + m + 1, j - m), (Gx, j + m, j - m - 1)):
                if 0 <= a < NN: M[j, a] += w
                if 0 <= b < NN: M[j, b] -= w
    return Gz, Gx, Q
class FS:
    nz, nx, nc, nw, mn = 3, 3, 5, 4, 3                           # fitted rows of Gz, Gx (from j = 1), columns, weights per position, columns of N
    def __init__(s, es, qs, vps=(2.,), cz=C4, J=8, NN=15, wt=None, cpl=True, cfl=1.0):
        s.cz, s.J, s.NN, s.cpl, s.cfl = cz, J, NN, cpl, cfl; s.B0 = base(NN, cz); s.sm = [(v, e, q) for v in vps for e in es for q in qs if abs(q*v - 1) > .03 and abs(q - 1) > .03]
        s.A = []
        for v, e, q in s.sm:                                    # h = vs = rho = 1, omega = e, s = q e; interior modes with discrete exponents
            m = dict(vp=v, vs=1., rho=1.); k = q*e; x, V = s.gen(m, k, e*e); zz = lambda z: np.exp(np.multiply.outer(z, x)); j = np.arange(NN); iV = np.linalg.inv(V)
            s.A.append(np.concatenate([(zz(j + .5)*V[0]) @ iV, (zz(j*1.)*V[1]) @ iV]).real)          # u at the grid points from (ux, uz, txz, tzz)(0)
        s.A = np.array(s.A); a = np.array(s.sm); s.v, s.e, s.k = a[:, 0], a[:, 1], a[:, 2]*a[:, 1]; s.wt = np.ones(len(a)) if wt is None else np.array([wt(*b) for b in s.sm])
    def gen(s, m, k, w2):
        x, V = M8.gen(m, k, w2, 0.); q0 = x.copy()
        for _ in range(30): x = x - (sum(2*c*np.sinh((i + .5)*x) for i, c in enumerate(s.cz)) - q0)/sum((2*i + 1)*c*np.cosh((i + .5)*x) for i, c in enumerate(s.cz))
        return x, V
    def p0(s):
        n = s.nz*(s.nc - 1) + s.nx*(s.nc - 1) + (s.nx*s.mn if s.cpl else 0) + 4*s.nw; return np.zeros(n)
    def ops(s, p):
        Gz, Gx, Q = (a.copy() for a in s.B0); n = s.NN; i = 0; nc = s.nc; p = np.asarray(p)
        for j in range(s.nz): r = Gz[j, :nc].copy(); r[0] -= Gz[j].sum(); r[1:] += p[i:i + nc - 1]; r[0] -= p[i:i + nc - 1].sum(); Gz[j, :nc] = r; i += nc - 1
        for j in range(1, 1 + s.nx): r = Gx[j, :nc].copy(); r[0] -= Gx[j].sum(); r[1:] += p[i:i + nc - 1]; r[0] -= p[i:i + nc - 1].sum(); Gx[j, :nc] = r; i += nc - 1
        if s.cpl:
            for j in range(1, 1 + s.nx):                         # columns j - 1 .. j + 1 (+ uz_0), row sum 1
                q = p[i:i + s.mn]; c = [j - 1, j + 1, 0 if j > 1 else 3]; Q[j, c] += q; Q[j, j] -= q.sum(); i += s.mn
        w = np.ones((4, n)); w[3, 0] = .5; W = p[i:].reshape(4, s.nw); w[:, :s.nw] *= np.exp(W); w[1, 0] = 0   # wn, wh, wx, wz
        return Gz, Gx, Q, w
    def KM(s, p, k, v):
        """K (stiffness) and mass for h = vs = rho = 1; k array -> batch"""
        Gz, Gx, Q, w = s.ops(p); n = s.NN; k = np.atleast_1d(k)[:, None, None]; v2 = (np.ones(len(k))*v)[:, None, None]**2; la = v2 - 2; Z = np.zeros((len(k), n, n)); E = np.eye(n)
        ez = np.concatenate([Z, Z + Gz], 2); ex = np.concatenate([k*E, Z], 2); es = np.concatenate([Z + Gx, -k*Q], 2); T = lambda a: np.swapaxes(a, 1, 2); wn, wh = w[0][None, :, None], w[1][None, :, None]
        return T(ez) @ (wn*(v2*ez + la*ex)) + T(ex) @ (wn*(v2*ex + la*ez)) + T(es) @ (wh*es), np.r_[w[2], w[3]]
    def trac(s, p):
        """2 x 2 surface traction (txz, tzz)(0)/(rho vs omega) left over for unit (ux, uz)(0); 0 = exact free surface"""
        K, M = s.KM(p, s.k, s.v); n, J = s.NN, s.J; ii = np.arange(2*n); K = K/M[None, :, None]; K[:, ii, ii] -= (s.e**2)[:, None]
        ro = np.r_[np.arange(J + 1), n + np.arange(J + 1)]; top = np.r_[np.arange(J), n + np.arange(J)]; lo = np.r_[np.arange(J, n), n + np.arange(J, n)]
        R = K[:, ro]; F = R[:, :, lo] @ s.A[:, lo]; F[:, :, 2:] *= s.e[:, None, None]; U = np.concatenate([R[:, :, top], F[:, :, 2:]], 2); cs = np.linalg.norm(U, axis=1)
        # state (ux, uz)(0) = unit of the smooth part, tractions unknown
        return -(np.linalg.solve(U/cs[:, None], F[:, :, :2])/cs[..., None])[:, -2:]
    def wmax(s, p, v):
        kk = np.array([0., M8.SX, np.sqrt(2)*M8.SX]); K, M = s.KM(p, kk, v); K = K[:, :, :]/np.sqrt(M)[None, :, None]/np.sqrt(M)[None, None, :]; d = (2*sum(abs(c) for c in s.cz))**2 + kk**2
        return np.linalg.eigvalsh(K)[:, -2:]/(v**2*d[:, None])
    def res(s, p, reg=1e-3):
        r = (s.trac(p)*s.wt[:, None, None]).ravel()/np.sqrt(len(s.sm)); c = np.concatenate([np.maximum(s.wmax(p, v)/s.cfl - 1, 0).ravel()*3 for v in sorted(set(s.v))]); return np.concatenate([r, c, reg*p])
    def fit(s, p=None, nfev=60, reg=1e-3): r = least_squares(s.res, s.p0() if p is None else p, max_nfev=nfev, args=(reg,), method='trf', x_scale=1.); return r.x, r
    def rayleigh(s, p, e, v, NN=None):
        """relative error of the slowness of the Rayleigh wave at omega h / vs = e (homogeneous half-space), x exact"""
        n0 = s.NN; s0 = s.B0; s.NN = NN or int(max(30, 40/e)); s.B0 = base(s.NN, s.cz); c = cR(v)
        f = lambda k: (lambda l: l[np.argmin(abs(l - e))] - e)(np.sqrt(np.maximum(np.linalg.eigvalsh(s.sm_(p, k, v)), 0)))
        try:
            a, b = e/c*.9995, e/c*1.0005; fa, fb = f(a), f(b)
            for _ in range(20):
                q = b - fb*(b - a)/(fb - fa); a, fa, b = b, fb, q; fb = f(b)
                if abs(fb) < 1e-11: break
            return b*c/e - 1
        finally: s.NN, s.B0 = n0, s0
    def sm_(s, p, k, v): K, M = s.KM(p, k, v); r = 1/np.sqrt(M); return K[0]*r[:, None]*r[None]
def cR(v):
    from scipy.optimize import brentq
    return brentq(lambda c: (2 - c*c)**2 - 4*np.sqrt(1 - (c/v)**2)*np.sqrt(1 - c*c), .3, .99999)
class FSR(FS):
    """+ Rayleigh term: lowest eigenvalue at the exact Rayleigh wavenumber; bounded traction residual"""
    cw, er, wr, NR = 3., (.4, .63, .79, .95, 1.27, 1.6), 20., 36
    def ray(s, p):
        n0, b0 = s.NN, s.B0; s.NN = s.NR; s.B0 = base(s.NR, s.cz); e = np.array(s.er); out = []
        try:
            for v in sorted(set(s.v)):
                K, M = s.KM(p, e/cR(v), v); r = 1/np.sqrt(M); l = np.linalg.eigvalsh(K*r[None, :, None]*r[None, None, :])[:, 0]; out.append(np.sqrt(np.maximum(l, 0))/e - 1)
        finally: s.NN, s.B0 = n0, b0
        return np.array(out)
    def res(s, p, reg=1e-3):
        Z = s.trac(p); H = np.eye(2) + np.swapaxes(Z, 1, 2) @ Z; L = np.linalg.cholesky(H); R = np.swapaxes(np.linalg.solve(L, np.swapaxes(Z, 1, 2)), 1, 2)
        r = (R*s.wt[:, None, None]).ravel()/np.sqrt(len(s.sm)); c = np.concatenate([np.maximum(s.wmax(p, v)/s.cfl - 1, 0).ravel()*s.cw for v in sorted(set(s.v))])
        return np.concatenate([r, s.wr*s.ray(p).ravel()/np.sqrt(len(s.er)), c, reg*p])
class FS3(FSR):
    """+ SH (vy, tyz, txy): same Gx, wn, wh, wx -> the closure is valid in 3D"""
    wsh = 1.
    def tsh(s, p):
        """tyz(0)/(rho vs omega) left over for unit uy(0), SH, for the (e, q) samples of the first vp/vs"""
        Gz, Gx, Q, w = s.ops(p); n, J = s.NN, s.J; out = []; E = np.arange(n)
        for (v, e, q), wt in zip(s.sm, s.wt):
            if v != s.sm[0][0]: continue
            k = q*e; x = np.sqrt(complex(k*k - e*e)); q0 = x
            for _ in range(30): x = x - (sum(2*c*np.sinh((i + .5)*x) for i, c in enumerate(s.cz)) - q0)/sum((2*i + 1)*c*np.cosh((i + .5)*x) for i, c in enumerate(s.cz))
            z = np.arange(n) + .5; a0 = np.cosh(x*z).real; a1 = (np.sinh(x*z)/q0*e).real          # unit uy(0); unit t(0)/(rho vs omega)
            A = (Gx.T*w[1]) @ Gx + np.diag(k*k*w[0] - e*e*w[2]); R = A[:J + 1]; U = np.c_[R[:, :J], R[:, J:] @ a1[J:]]; out.append(-np.linalg.solve(U, R[:, J:] @ a0[J:])[-1]*wt)
        return np.array(out)
    def res(s, p, reg=1e-3): t = s.tsh(p); return np.r_[super().res(p, reg), s.wsh*t/np.sqrt(1 + t*t)/np.sqrt(len(t))]
class FS4(FS3):
    """+ Rayleigh amplitude: uz(0)^2/energy and |ux/uz|(0) with the slope formula (9 ux0 - ux1)/8 + 3/8 h ux'(0)"""
    wa, whv = .5, .5
    def amp(s, p):
        n0, b0 = s.NN, s.B0; s.NN = s.NR; s.B0 = base(s.NR, s.cz); e = np.array(s.er); out = []
        try:
            for v in sorted(set(s.v)):
                c = cR(v); K, M = s.KM(p, e/c, v); r = 1/np.sqrt(M); V = np.linalg.eigh(K*r[None, :, None]*r[None, None, :])[1][:, :, 0]*r; n = s.NR; k = e/c; a = k*np.sqrt(1 - (c/v)**2); b = k*np.sqrt(1 - c*c); q = 2*a*k/(k*k + b*b)
                E = k*k/(2*a) + q*q*b*b/(2*b) - 2*k*q*b/(a + b) + a*a/(2*a) + q*q*k*k/(2*b) - 2*a*q*k/(a + b); uz = a - q*k; hv = abs((k - q*b)/uz)
                out += [s.wa*(V[:, n]**2*E/uz**2 - 1), s.whv*(np.abs((9*V[:, 0] - V[:, 1])/8 - 3/8*k*V[:, n])/np.abs(V[:, n])/hv - 1)]
        finally: s.NN, s.B0 = n0, b0
        return np.array(out)
    def res(s, p, reg=1e-3): return np.r_[super().res(p, reg), s.amp(p).ravel()/np.sqrt(len(s.er))]
