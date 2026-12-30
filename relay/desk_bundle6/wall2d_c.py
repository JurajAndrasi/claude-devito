"""wall2d_c -- D5: as wall2d_b.py, more general: hx and hz separate, vertical or horizontal surface force, vz and vx at the surface.
python wall2d_c.py <hx> <hz> <afda|name of a closure json> <z|x> <T> <out.npy> [mix json | -] [base block json | -] [wall block json]   RECIP section: rock x < 0, 25 m silt x > 0 over rock; periodic in x, rigid bottom at 150 m.
closure json: Gz (3 x 7), Gx (3 x 7), Q (3 x 5), w (4 x 4: wn wh wx wz), RZ (vz rows), RX (vx0, vx1, h dx vz0), cz. mix: this closure and z stencil in the rock columns."""
import sys, json, time, numpy as np, scipy.sparse as sp, fsmodal as F
C8 = (1.216774, -0.093006, 0.014743, -0.001645); LR, LS, H, D, XS = 400., 500., 150., 25., 100.; SILT, ROCK = dict(vp=500., vs=200., rho=1800.), dict(vp=2000., vs=1000., rho=2200.); REC = [-100., -50., -20., 20., 200., 300., 400.]
def cops(c, n):
    Gz, Gx, Q = np.zeros((n, n)), np.zeros((n, n)), np.eye(n); w = np.ones((4, n)); w[:, :4] = c['w']
    for j in range(n):
        for m, a_ in enumerate(c['cz']):
            for M, a, b in ((Gz, j + m + 1, j - m), (Gx, j + m, j - m - 1)):
                if 0 <= a < n: M[j, a] += a_
                if 0 <= b < n: M[j, b] -= a_
    Gz[:3] = 0; Gx[:4] = 0; Q[:4] = 0; Gz[:3, :7] = c['Gz']; Gx[1:4, :7] = c['Gx']; Q[1:4, :5] = c['Q']; return Gz, Gx, Q, w
def build(hx, hz, surf, force, mix=None, blk=None, wal=None):
    nx, nz = int(round((LR + LS)/hx)), int(round(H/hz)); K = lambda a, b: sp.kron(a, b, format='csr'); I = sp.identity; s = sp.csr_matrix; N = nx*nz; d = sp.diags
    Dx = sp.lil_matrix((nx, nx))
    for i in range(nx):
        for q, c in enumerate(C8): Dx[i, (i + 1 + q) % nx] += c/hx; Dx[i, (i - q) % nx] -= c/hx
    Dx = Dx.tocsr(); Ix, Iz = I(nx), I(nz); S1 = np.eye(nz); S1[0, 0] = 0
    xf = lambda x: np.clip((x + hx/2)/hx, 0, 1)*np.clip((LS - x + hx/2)/hx, 0, 1); zf = lambda z: np.clip((D - z + hz/2)/hz, 0, 1)
    xn, xh = np.arange(nx)*hx - LR, (np.arange(nx) + .5)*hx - LR; zn, zh = (np.arange(nz) + .5)*hz, np.arange(nz)*hz; fr = lambda x, z: np.outer(xf(x), zf(z)).ravel()
    M = dict(P=(2200*2e3**2, 1800*5e2**2), mu=(2200*1e6, 1800*4e4)); hm = lambda q, f: 1/((1 - f)/M[q][0] + f/M[q][1]); fn, fs, fx, fz = fr(xn, zn), fr(xh, zh), fr(xh, zn), fr(xn, zh)
    P, mn, mu = hm('P', fn), hm('mu', fn), hm('mu', fs); la = P - 2*mn; rx, rz = 2200 - 400*fx, 2200 - 400*fz; O = s((N, N)); DT = (-Dx.T).tocsr()
    if surf == 'afda':
        Dt, Dz, d0, Dh = F.ops(nz, hz); q = S1.copy(); q[1, 0] -= d0[1]; B = sp.bmat([[K(DT, Iz), O], [O, K(Ix, s(Dh))], [K(Ix, s(S1 @ Dz)), K(Dx, s(q))]], format='csr'); V = sp.bmat([[K(Dx, Iz), O, K(Ix, s(Dh))], [O, K(Ix, s(Dt)), K(DT, Iz)]], format='csr')
        RZ = {0: 1.}; FZ = {0: 352/105, 1: -16/105}; RX, FX = {0: 9/8, 1: -1/8}, {0: 11/12, 1: -1/24}; sl = 3/8; FS = {m: sl*v for m, v in FZ.items()}
    else:
        c = json.load(open(surf)); Gz, Gx, Q, w = cops(c, nz); t = lambda a: np.tile(a, nx); wn, wh, wx, wz = (t(a) for a in w); kn, kh = [I(nx), None], [I(nx), None]; parts = [(1., 1., Gz, Gx, Q)]
        if mix:
            c2 = json.load(open(mix)); G2 = cops(c2, nz); sn, ss = (xn >= -1e-9) & (xn < LS), (xh > 0) & (xh < LS); w2 = G2[3]; pick = lambda m, a, b: np.where(np.repeat(m, nz), t(a), t(b)); wn, wh, wx, wz = pick(sn, w[0], w2[0]), pick(ss, w[1], w2[1]), pick(ss, w[2], w2[2]), pick(sn, w[3], w2[3]); parts = [(sn*1., ss*1., Gz, Gx, Q), (1. - sn, 1. - ss, *G2[:3])]
        Z_ = lambda i, hh: sum(K(d(p[i]*np.ones(nx)), s(p[hh])) for p in parts); B = sp.bmat([[K(DT, Iz), O], [O, Z_(0, 2)/hz], [Z_(1, 3)/hz, sum(K(d(p[1]*np.ones(nx)) @ Dx, s(p[4])) for p in parts)]], format='csr')
        V = -(d(1/np.r_[wx, wz]) @ B.T @ d(np.r_[wn, wn, wh])).tocsr(); RZ = dict(enumerate(c['RZ'])); RX = {0: c['RX'][0], 1: c['RX'][1]}; sl = c['RX'][2]; FZ = {m: v/w[3, m] for m, v in RZ.items()}; FX = {m: v/w[2, m] for m, v in RX.items()}; FS = {0: sl/w[3, 0]}
    C = sp.bmat([[d(P), d(la), None], [d(la), d(P), None], [None, None, d(mu)]], format='csr'); BI = d(1/np.r_[rx, rz])
    if blk:                                                      # base blocks in the columns that are silt from wall to wall
        m = F.medium(nz, 1., D/hz, json.load(open(blk)), hard=ROCK, soft=SILT); g_ = hx*(2.6 if wal else .6); cn, ch = ((x > g_) & (x < LS - g_) for x in (xn, xh)); D_ = lambda c: d(c.astype(float)); on, oh = (d(np.repeat(~c, nz).astype(float)) for c in (cn, ch)); Kn, Kh = (lambda a: K(D_(cn), s(a))), (lambda a: K(D_(ch), s(a)))
        Cz, L = m['Cz'], m['L']; CL = Cz @ L; C = sp.bmat([[Kn(L.T @ CL + m['X']), Kn(CL.T), None], [Kn(CL), Kn(Cz), None], [None, None, Kh(m['Cs'])]], format='csr') + d(np.r_[np.repeat(~cn, nz), np.repeat(~cn, nz), np.repeat(~ch, nz)].astype(float)) @ C
        wm = np.r_[wx, wz]; BI = d(np.sqrt(1/wm)) @ sp.bmat([[Kh(m['Bx']) + oh @ d(1/rx), None], [None, Kn(m['Bz']) + on @ d(1/rz)]], format='csr') @ d(np.sqrt(wm))
    if wal:                                                      # the same blocks turned by 90 deg for the walls at x = 0 and x = LS, rows above the base blocks, table offset 0 (wall on a node)
        T = json.load(open(wal)); Bq = {q: np.array(T['blocks'][q][0])*T['scale'][q] for q in T['scale']}; jn, jh = np.arange(int(D/hz) - 2), np.arange(int(D/hz) - 1); C, BI = C.tolil(), BI.tolil(); sw = np.sqrt(np.r_[wx, wz])
        for x0, sg in ((0., 1), (LS, -1)):
            k = int(round((x0 + LR)/hx)); inn = [k + sg*q for q in (-1, 0, 1, 2)]; ih = [k + sg*q - (sg < 0) for q in (-1, 0, 1)]; inn = [i % nx for i in inn]; ih = [i % nx for i in ih]
            for j in jn:                                         # txx = Cz (exx + L ezz), tzz = L' txx + X ezz; density of vz at node columns, of vx at half columns
                a = np.array([i*nz + j for i in inn]); Cz, L, X = Bq['Cz'], Bq['L'], Bq['X']; CL = Cz @ L; q = np.r_[a, N + a]; C[np.ix_(q, q)] = np.block([[Cz, CL], [CL.T, L.T @ CL + X]])
                b = np.array([i*nz + j for i in ih]); BI[np.ix_(b, b)] = Bq['Bz']/sw[b][:, None]*sw[b][None]
            for j in jh:
                b = np.array([i*nz + j for i in ih]); C[np.ix_(2*N + b, 2*N + b)] = Bq['Cs']; a = N + np.array([i*nz + j for i in inn]); BI[np.ix_(a, a)] = Bq['Bx']/sw[a][:, None]*sw[a][None]
        C, BI = C.tocsr(), BI.tocsr()
    dv = BI @ V; ix = lambda x: int(round((x + LR)/hx)); f = np.zeros(2*N); i0 = ix(XS); vol = 1800*hx*hz
    w8 = {0: 1225/2048, 1: -245/2048, 2: 49/2048, 3: -5/2048}      # 8-point interpolation half -> node
    pts = lambda x: [(ix(x) + q, c) for q, c in w8.items()] + [(ix(x) - 1 - q, c) for q, c in w8.items()]
    if force == 'z':
        for m, c_ in FZ.items(): f[N + i0*nz + m] += c_/vol
    else:
        for i, a in pts(XS):
            for m, c_ in FX.items(): f[i*nz + m] += a*c_/vol
            col = Dx[i].toarray().ravel()                          # vx(0) = RX.vx + sl hz dx vz0 -> transpose
            for m, c_ in FS.items():
                for j in np.nonzero(col)[0]: f[N + j*nz + m] += a*col[j]*hz*c_/vol
    R = sp.lil_matrix((2*len(REC), 2*N)); nr = len(REC)
    for r, x in enumerate(REC):
        for m, c_ in RZ.items(): R[r, N + ix(x)*nz + m] = c_
        for i, a in pts(x):
            for m, c_ in RX.items(): R[nr + r, i*nz + m] += a*c_
            col = Dx[i].toarray().ravel()
            for j in np.nonzero(col)[0]: R[nr + r, N + j*nz] += a*col[j]*hz*sl
    return B, C, dv, f, R.tocsr(), (fx, fz, fn, fs)
def run(hx, hz, surf, force, T, dt, mix=None, blk=None, wal=None, fp=14.):
    B, C, dv, f, R, (fx, fz, fn, fs) = build(hx, hz, surf, force, mix, blk, wal); N = len(fn); dq = lambda f_: np.exp(-np.pi*fp*dt*((1 - f_)/100 + f_/20)); av, at = np.r_[dq(fx), dq(fz)], np.r_[dq(fn), dq(fn), dq(fs)]
    v, t_ = np.zeros(2*N), np.zeros(3*N); nt = int(round(T/dt)); out = np.zeros((nt, R.shape[0])); t0 = 1.3/fp; A1, A2 = (C @ B)*dt, dv*dt; tt = time.time(); f = f*dt
    for n in range(nt):
        a = (np.pi*fp*((n + .5)*dt - t0))**2; v += A2 @ t_ + f*(1 - 2*a)*np.exp(-a); v *= av; t_ += A1 @ v; t_ *= at; out[n] = R @ v
    print(hx, hz, surf, force, mix, blk, wal, 'nt', nt, 'max', abs(out).max(0), '%.0f s' % (time.time() - tt), flush=True); return out
if __name__ == '__main__':
    hx, hz, surf, fo, T, name = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5]), sys.argv[6]; a7 = [None if a == '-' else a for a in sys.argv[7:]] + [None]*3; mix, blk, wal = a7[:3]
    sub = max(1, int(np.ceil(2.5/min(hx, hz)*1.02))); dt = 5e-4/sub; o = run(hx, hz, surf, fo, T, dt, mix, blk, wal); np.save(name, dict(t=(np.arange(len(o)) + 1)*dt, v=o, dt=dt), allow_pickle=True)
