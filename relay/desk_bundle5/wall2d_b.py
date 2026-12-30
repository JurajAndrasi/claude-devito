"""wall2d_b -- D4, as wall2d.py plus surf = sym8 (SO8 minimax in z) and symb / sym8b (vp 500 base blocks in the silt columns x > 0).
 2D P-SV velocity-stress run of the RECIP section (rock x < 0, 25 m silt x > 0, over rock), vertical surface force in the silt, time domain.
python wall2d.py <h> <afda|sym> <T> <out.npy>   periodic in x (400 m rock + 500 m silt), rigid bottom at 150 m, Q 20 / 100 at 14 Hz by a damping factor (Q ~ f)."""
import sys, json, time, numpy as np, scipy.sparse as sp, fsmodal as F, wavecrit as WC, fs_sym_recip as Y4, fs_sym8_recip as Y8
C8 = (1.216774, -0.093006, 0.014743, -0.001645); LR, LS, H, D, XS = 400., 500., 150., 25., 100.; REC = [-100., -50., -20., 20., 200., 300., 400.]
def run(h, surf, T, dt, fp=14.):
    nx, nz = int(round((LR + LS)/h)), int(round(H/h)); K = lambda a, b: sp.kron(a, b, format='csr'); I = sp.identity; s = sp.csr_matrix; N = nx*nz
    Dx = sp.lil_matrix((nx, nx))
    for i in range(nx):
        for q, c in enumerate(C8): Dx[i, (i + 1 + q) % nx] += c/h; Dx[i, (i - q) % nx] -= c/h
    Dx = Dx.tocsr(); Ix, Iz = I(nx), I(nz); S1 = np.eye(nz); S1[0, 0] = 0
    xf = lambda x: np.clip((x + h/2)/h, 0, 1)*np.clip((LS - x + h/2)/h, 0, 1); zf = lambda z: np.clip((D - z + h/2)/h, 0, 1)     # silt fraction of the cell
    xn, xh = np.arange(nx)*h - LR, (np.arange(nx) + .5)*h - LR; zn, zh = (np.arange(nz) + .5)*h, np.arange(nz)*h; fr = lambda x, z: np.outer(xf(x) + (abs(x + LR) < h/2 - 1e-9)*.0, zf(z)).ravel()
    M = dict(P=(2200*2e3**2, 1800*5e2**2), mu=(2200*1e6, 1800*4e4), rho=(2200., 1800.)); hm = lambda q, f: 1/((1 - f)/M[q][0] + f/M[q][1]); fn, fs, fx, fz = fr(xn, zn), fr(xh, zh), fr(xh, zn), fr(xn, zh)
    P, mn, mu = hm('P', fn), hm('mu', fn), hm('mu', fs); la = P - 2*mn; rx, rz = 2200 - 400*fx, 2200 - 400*fz; d = sp.diags; O = s((N, N))
    if surf == 'afda':
        Dt, Dz, d0, Dh = F.ops(nz, h); q = S1.copy(); q[1, 0] -= d0[1]; B = sp.bmat([[K(-Dx.T, Iz), O], [O, K(Ix, s(Dh))], [K(Ix, s(S1 @ Dz)), K(Dx, s(q))]], format='csr'); V = sp.bmat([[K(Dx, Iz), O, K(Ix, s(Dh))], [O, K(Ix, s(Dt)), K(-Dx.T, Iz)]], format='csr')
        src = {0: 352/105, 1: -16/105}; sx = {}; rec = {0: 1.}; rdx = {}
    else:
        Y = Y8 if '8' in surf else Y4; RZ = Y.RZB if surf[-1] == 'b' else Y.RZ; Gz, Gx, Q, (wn, wh, wx, wz) = Y.ops(nz); Gx[0] = 0; Q[0] = 0; B = sp.bmat([[K(-Dx.T, Iz), O], [O, K(Ix, s(Gz/h))], [K(Ix, s(Gx/h)), K(Dx, s(Q))]], format='csr'); t = lambda a: np.tile(a, nx)
        V = -(d(1/np.r_[t(wx), t(wz)]) @ B.T @ d(np.r_[t(wn), t(wn), t(wh)])).tocsr(); src = {m: RZ[m]/wz[m] for m in range(3)}; sx = {m: RZ[3 + m]/wx[m] for m in range(2)}; rec = {m: RZ[m] for m in range(3)}; rdx = {m: RZ[3 + m] for m in range(2)}
    C = sp.bmat([[d(P), d(la), None], [d(la), d(P), None], [None, None, d(mu)]], format='csr'); BI = d(1/np.r_[rx, rz])
    if surf[-1] == 'b':                                          # blocks: columns that are silt from wall to wall
        m = F.medium(nz, 1., D/h, json.load(open('iim_recip_vp500.json')), hard=WC.ROCK, soft=WC.SILT); cn, ch = ((x > h*.6) & (x < LS - h*.6) for x in (xn, xh)); kn, kh = (d(c.astype(float)) for c in (cn, ch)); on, oh = (d(np.repeat(~c, nz).astype(float)) for c in (cn, ch)); Kn, Kh = (lambda k: (lambda a: K(k, s(a))))(kn), (lambda k: (lambda a: K(k, s(a))))(kh)
        Cz, L = m['Cz'], m['L']; CL = Cz @ L; C = sp.bmat([[Kn(L.T @ CL + m['X']), Kn(CL.T), None], [Kn(CL), Kn(Cz), None], [None, None, Kh(m['Cs'])]], format='csr') + d(np.r_[np.repeat(~cn, nz), np.repeat(~cn, nz), np.repeat(~ch, nz)].astype(float)) @ C; BI = sp.bmat([[Kh(m['Bx']) + oh @ d(1/rx), None], [None, Kn(m['Bz']) + on @ d(1/rz)]], format='csr')
        wm = np.r_[np.tile(wx, nx), np.tile(wz, nx)]; BI = d(np.sqrt(1/wm)) @ BI @ d(np.sqrt(wm)); print('asym C', abs(C - C.T).max()/abs(C).max())
    dv = BI @ V; ix = lambda x: int(round((x + LR)/h)); DT = (-Dx.T).tocsr()
    f = np.zeros(2*N); i0 = ix(XS)
    for m, c in src.items(): f[N + i0*nz + m] += c/(1800*h*h)
    for m, c in sx.items(): col = DT[i0].toarray().ravel()*h*c/(1800*h*h); j = np.nonzero(col)[0]; f[j*nz + m] += col[j]                      # transpose of h dx ux
    R = sp.lil_matrix((len(REC), 2*N))
    for r, x in enumerate(REC):
        for m, c in rec.items(): R[r, N + ix(x)*nz + m] = c
        for m, c in rdx.items():
            col = DT[ix(x)].toarray().ravel()*h*c
            for j in np.nonzero(col)[0]: R[r, j*nz + m] = col[j]
    R = R.tocsr(); dq = lambda f_: np.exp(-np.pi*fp*dt*((1 - f_)/100 + f_/20)); av, at = np.r_[dq(fx), dq(fz)], np.r_[dq(fn), dq(fn), dq(fs)]
    v, t_ = np.zeros(2*N), np.zeros(3*N); nt = int(round(T/dt)); out = np.zeros((nt, len(REC))); t0 = 1.3/fp; A1, A2 = (C @ B)*dt, dv*dt; tt = time.time(); f = f*dt
    for n in range(nt):
        a = (np.pi*fp*((n + .5)*dt - t0))**2; v += A2 @ t_ + f*(1 - 2*a)*np.exp(-a); v *= av; t_ += A1 @ v; t_ *= at; out[n] = R @ v
    print(h, surf, 'nt', nt, 'max', abs(out).max(0), '%.0f s' % (time.time() - tt), flush=True); return out
if __name__ == '__main__':
    h, surf, T, name = float(sys.argv[1]), sys.argv[2], float(sys.argv[3]), sys.argv[4]; sub = max(1, int(np.ceil(2.5/h*1.02))); dt = 5e-4/sub; o = run(h, surf, T, dt); np.save(name, dict(t=(np.arange(len(o)) + 1)*dt, v=o, dt=dt), allow_pickle=True)
