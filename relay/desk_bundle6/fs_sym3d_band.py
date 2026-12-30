"""fs_sym3d_band -- 3D velocity-stress test of the symmetric surface (cl_band.json) with laterally varying silt; float32, sparse matrices, numpy / scipy only.
python fs_sym3d_band.py [wall|dip|random] [T]   periodic x, y (SO8 minimax), rigid bottom, white-noise start; prints window maxima of |v| and the energy."""
import sys, time, numpy as np, scipy.sparse as sp, wall2d_c as WL, json
C8 = (1.216774, -0.093006, 0.014743, -0.001645)
def build(kind, n=(12, 12, 16), h=2.5):
    nx, ny, nz = n; Gz, Gx, Q, w = WL.cops(json.load(open('cl_band.json')), nz); I = sp.identity; K = lambda a, b, c: sp.kron(sp.kron(a, b), c, format='csr'); s = sp.csr_matrix; N = nx*ny*nz; O = s((N, N))
    def d(m):                                                    # node -> half, periodic
        D = sp.lil_matrix((m, m))
        for i in range(m):
            for q, c in enumerate(C8): D[i, (i + 1 + q) % m] += c/h; D[i, (i - q) % m] -= c/h
        return D.tocsr()
    Dx, Dy, Ix, Iy, Iz = d(nx), d(ny), I(nx), I(ny), I(nz); kz, kx, kq = s(Gz/h), s(Gx/h), s(Q)
    B = sp.bmat([[K(-Dx.T, Iy, Iz), None, O], [None, K(Ix, -Dy.T, Iz), None], [None, None, K(Ix, Iy, kz)], [K(Ix, Dy, Iz), K(Dx, Iy, Iz), None],
                 [K(Ix, Iy, kx), None, K(Dx, Iy, kq)], [None, K(Ix, Iy, kx), K(Ix, Dy, kq)]], format='csr')              # exx eyy ezz exy exz eyz from (vx, vy, vz)
    X, YY, Z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz) + .5, indexing='ij'); rng = np.random.default_rng(0)
    soft = {'wall': (X < nx//2) & (Z*h < 25), 'dip': Z*h < 12 + 6.5*(1 + np.sin(2*np.pi*X/nx)*np.cos(2*np.pi*YY/ny)), 'random': rng.random(X.shape) < .5}[kind]
    vs = np.where(soft, 200., 1000.); rho = np.where(soft, 1800., 2200.); mu = rho*vs**2; la = np.where(soft, 4.25, 2.)*mu      # vp 500 / 2000
    up = lambda a: np.concatenate([a[..., :1], a[..., :-1]], 2); a2 = lambda a, x: (a + np.roll(a, -1, x))/2; hx, hy = a2(1/mu, 0), a2(1/mu, 1)
    mm = [1/a2(hx, 1), 2/(hx + up(hx)), 2/(hy + up(hy))]; rr = [a2(rho, 0), a2(rho, 1), (rho + up(rho))/2]; W = [np.broadcast_to(a, X.shape) for a in w]
    f = lambda a: np.asarray(a, np.float32).ravel(); return B, la, mu, mm, rr, W, f, N
def run(kind, T, nwin=12):
    B, la, mu, mm, rr, (wn, wh, wx, wz), f, N = build(kind); D = sp.diags; F = np.float32
    C = sp.bmat([[D(((la + 2*mu) if i == j else la).ravel()) if max(i, j) < 3 else (D(mm[i - 3].ravel()) if i == j else None) for j in range(6)] for i in range(6)], format='csr')
    W = np.concatenate([wn.ravel()]*4 + [wh.ravel()]*2); m = np.concatenate([(rr[0]*wx).ravel(), (rr[1]*wx).ravel(), (rr[2]*wz).ravel()]); dv = D(1/m) @ B.T @ D(W)
    v = np.random.default_rng(1).normal(size=3*N); x = v.copy()
    for _ in range(300): y = dv @ (C @ (B @ x)); l = np.linalg.norm(y)/np.linalg.norm(x); x = y/np.linalg.norm(y)
    dt = .95*2/np.sqrt(l); B, C, dv, v, t = B.astype(F), C.astype(F), dv.astype(F), v.astype(F), np.zeros(6*N, F); ns = int(T/dt); nw = ns//nwin; mx = 0; d = F(dt); t0 = time.time(); print(kind, 'dt', dt, 'steps', ns, flush=True)
    for i in range(1, ns + 1):
        t += d*(C @ (B @ v)); v -= d*(dv @ t)
        if i % 50 == 0: mx = max(mx, float(np.abs(v).max()))
        if i % nw == 0: print('%6.1f s  max|v| %.4f  kinetic energy %.5e  (%.0f s)' % (i*dt, mx, float((m*v.astype(float)**2).sum()/2), time.time() - t0), flush=True); mx = 0
if __name__ == '__main__': run(sys.argv[1] if len(sys.argv) > 1 else 'wall', float(sys.argv[2]) if len(sys.argv) > 2 else 120.)
