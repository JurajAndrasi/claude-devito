"""python mk_ky_model.py out.bin [key=value ...]   (desk 2, E19) tables of the stage-1 x-z numerics for ky2d.cu; numpy only.
RECIP section: rock x < 0, silt (25 m) x > 0 over rock. Fine grid h 2.5 (z stretched to R h at z_I), coarse grid R h below. All z operators come from desk 1's symmetric surface and desk 5's
tables with desk 3's sbp rows (h5sbp.py 'patch'); momentum rows = -(strain rows)^T by construction. Base blocks: iim_recip_so8z.json (argument blk=<json>, blk=0: none).
Keys: nx fine x points (3 n + 1), x0 left edge, depth, W CPML cells of the fine grid, dt [ms], fp source frequency, src f x|y|z at xs, nu viscosity."""
import sys, json, numpy as np
C8, C4 = (1.216774, -0.093006, 0.014743, -0.001645), (9/8, -1/24)
GZ = [[-1.288796760367, 1.162030839079, 0.1018587272097, 0.04078866911053, -0.0346631190391, 0.01878164400668, 0], [0.2346991279549, -1.262135637993, 1.077221771973, -0.04717111316868, 0.001648481035277, -0.004262629801091, 0], [-0.08322687628181, 0.1451191924579, -1.206145260144, 1.227121399408, -0.09679642508525, 0.0155729696445, -0.001645]]
GX = [[-1.034867462585, 1.120848538318, -0.110150631927, 0.01729643313159, 0.007311519534926, -0.0004383964722324, 0], [0.059689532615, -1.179491369551, 1.209264261931, -0.1002571464278, 0.01385667964522, -0.003061958212375, 0], [-0.01892136145454, 0.0971280954294, -1.216352964242, 1.216875089483, -0.09205037329739, 0.01496651408143, -0.001645]]
FQ = [0.07623955315968, 0.9917452608168, -0.1039036615077, 0.03591884753126]
WT = [[1.029330641729, 0.9670596475094, 1.006551679674, 1.002200688878], [1., 1.238585768927, 1.01876493346, 0.9905810475768], [1.023898823365, 0.9728641347211, 1.00844478088, 1.001109661164], [0.4400460621966, 1.084723107202, 0.9848658824955, 0.9965395439286]]
RZ = [0.993, 0.109, -0.103, 0.097, -0.016]
def spacing(KI, n, h=2.5, zu=30., g=.16, R=3):
    ku = int(np.ceil((zu+h/2)/h-1e-9)); lr = np.log(R)*np.pi/(2*g); S = lambda k: np.exp(np.log(R)*.5*(1-np.cos(np.pi*np.clip((np.asarray(k, float)-ku)/lr, 0, 1))))
    k = np.linspace(0, KI+.5, 200001); s = S(k); zI = -h/2+h*(np.sum((s[1:]+s[:-1])/2)*(k[1]-k[0])); return h*np.r_[S(np.arange(1, KI+1)), np.full(n-KI, R)], h*np.r_[S(np.arange(KI)+.5), np.full(n-KI, R)], zI
def zops(KI, n, blend=8):
    """Gz (node <- half vz), Gx (half <- node vx) in index space; node row j lies below half row j, half row 0 = surface, half row KI = z_I. SO8 -> SO4 in <blend> rows, SO4 across z_I"""
    ke = KI-6; nb = min(blend, ke-5); b = np.clip((np.arange(n+1)-ke)/nb+1, 0, 1); G = []
    for half in (0, 1):                                                              # 0: node row j = main-code row j + 1
        M = np.zeros((n, n))
        for j in range(n):
            q = b[j+1-half]; c = (1-q)*np.array(C8)+q*np.array(C4+(0, 0))
            for m, a in enumerate(c):
                for i, w in ((j+1+m-half, a), (j-m-half, -a)):
                    if 0 <= i < n: M[j, i] += w
        M[half:3+half] = 0; M[half:3+half, :7] = (GZ, GX)[half]
        if half: M[0] = 0
        G.append(M)
    return G
def lagr(R, k, nx, ncx):
    """x transfer at z_I: P (fine <- coarse, 4-point cubic), Q = P^T / R; k = 0 integer, 1 half positions"""
    P = np.zeros((nx, ncx))
    for i in range(nx):
        x = (i+.5*k)/R-.5*k; i0 = int(np.floor(x+1e-9)); 
        for a in range(-1, 3):
            w = np.prod([(x-i0-c)/(a-c) for c in range(-1, 3) if c != a])
            if 0 <= i0+a < ncx and abs(w) > 1e-12: P[i, i0+a] = w
    return P, P.T/R
def gmb(Q, f=(4.81, 32.41), lo=6., hi=24., f0=13.):
    """two mechanisms, constant Q in lo-hi: Y_l and M_U / M(nominal), velocity kept at f0"""
    w, wl = 2*np.pi*np.linspace(lo, hi, 60), 2*np.pi*np.array(f); A = np.array([(a*w+a*a/Q)/(a*a+w*w) for a in wl]).T; Y = np.linalg.lstsq(A, np.full(60, 1/Q), rcond=None)[0]
    m = 1-sum(y*a/(a+2j*np.pi*f0) for y, a in zip(Y, wl)); return Y, 1/(1/np.real(1/np.sqrt(m)))**2
def cpml(p, W, dt, h, fa, vmax=2018., rc=1e-6): sg = 3*vmax*np.log(1/rc)/(2*W*h)*p**2; al = 2*np.pi*fa; b = np.exp(-(sg+al)*dt); return np.where(p > 0, sg/(sg+al)*(b-1), 0.), np.where(p > 0, b, 0.)
def model(nx=889, x0=-615., depth=500., W=42, WB=14, dt=.588, h=2.5, KI=27, xs=-10., src='z', nu=500., fa=3., blk='iim_recip_so8z.json', Q=1, R=3, **_):
    nx += (1-nx) % R; dt *= 1e-3; H = R*h; ncx = (nx-1)//R+1; zI = spacing(KI, KI+1)[2]; nc = int(np.ceil((depth-zI)/H))+WB; n = KI+nc; dn, dh, _z = spacing(KI, n); wn, wh, wx, wz = [np.r_[a, np.ones(n-4)] for a in WT]
    Gz, Gx = zops(KI, n); Gz, Gx = Gz/dn[:, None], Gx/dh[:, None]; T = lambda G, a, b: -(G.T*a)/b[:, None]; Mn, Mh = T(Gx, wh*dh, wx*dn), T(Gz, wn*dn, wz*dh)          # weights with cell heights
    zh = np.r_[0, np.cumsum(dn)][:n]; zn = np.cumsum(dn)-dn/2; xi = {1: (x0+h*np.arange(nx), x0+h*(np.arange(nx)+.5)), 0: (x0+H*np.arange(ncx), x0+H*(np.arange(ncx)+.5))}
    qa, qb, qz = np.ones(KI), np.zeros(KI), np.ones(KI); m = np.arange(4); qa[0] = qa[1] = 0; qb[:4] = np.array(FQ)*wh[1]*dh[1]/(wz[:4]*dh[:4]); qa[2:4] = wh[2:4]/wz[2:4]; qz[:2] = 0
    s_, r_ = dict(p=500., s=200., r=1800., qp=40., qs=20.), dict(p=2000., s=1000., r=2200., qp=200., qs=100.); g = {k: (gmb(s_[k]), gmb(r_[k])) for k in ('qp', 'qs')}
    U = [dict(P=q['r']*q['p']**2*(g['qp'][i][1] if Q else 1), mu=q['r']*q['s']**2*(g['qs'][i][1] if Q else 1)) for i, q in enumerate((s_, r_))]; hm = lambda f, k: 1/(f/U[0][k]+(1-f)/U[1][k])
    def frac(x, z, fine): return np.outer(np.clip((25.-z)/h+.5, 0, 1), np.clip(x/h+.5, 0, 1)) if fine else np.zeros((len(z), len(x)))
    def cells(fine):
        i = slice(0, KI) if fine else slice(KI, n); X = xi[fine]; nn, hn, nh, hh = frac(X[0], zn[i], fine), frac(X[1], zn[i], fine), frac(X[0], zh[i], fine), frac(X[1], zh[i], fine); b = lambda f: dt/(f*s_['r']+(1-f)*r_['r'])
        y = lambda f, k, l: (f*g[k][0][0][l]+(1-f)*g[k][1][0][l])*(1. if Q else 0.); P, mu = hm(nn, 'P'), hm(nn, 'mu'); MQ = [2*mu*y(nn, 'qs', l) for l in (0, 1)]; LQ = [P*y(nn, 'qp', l)-MQ[l] for l in (0, 1)]; o = [b(hn), b(nn), b(nh), dt*(P-2*mu), dt*2*mu]
        o += [dt*hm(f, 'mu') for f in (hn, hh, nh)]+[dt*a for a in LQ+MQ]+[dt*hm(f, 'mu')*y(f, 'qs', l) for f in (hn, hh, nh) for l in (0, 1)]; return np.array(o)
    cf, cc = cells(1), cells(0); al = np.concatenate([cf.reshape(18, -1), cc.reshape(18, -1)], 1); lut, inv = np.unique(np.float64(al), axis=1, return_inverse=True); inv = inv.ravel(); pr = lambda x, a, b, w: np.maximum(np.clip((a+w-x)/w, 0, 1), np.clip((x-b+w)/w, 0, 1))
    xl, xr = x0, x0+(nx-1)*h; cx = {q: np.array(sum([cpml(pr(x, xl, xr, W*h), W, dt, h, fa) for x in xi[q]], ())).T for q in (1, 0)}; zb = zh[-1]+dn[-1]; cz = np.array(sum([cpml(np.clip((z[n-WB:]-zb+WB*H)/(WB*H), 0, 1), WB, dt, H, fa) for z in (zn, zh)], ())).T if WB else np.zeros((0, 4))
    mz = lambda z: .5+.5*np.cos(np.pi*np.clip((z-50)/50, 0, 1)); nzv = int((zn[:KI] < 100).sum()); xv = nx-1-W; nuc = np.array([dt*nu/h**2*np.outer(mz(z[:nzv]), pr(x[xv:], xl-1e9, xr, W*h)**2) for x, z in ((xi[1][1], zn), (xi[1][0], zn), (xi[1][0], zh))])
    PQ = [lagr(R, k, nx, ncx) for k in (0, 1)]; xb = int(np.argmax(xi[1][0] > .6*h)); D = [np.zeros((4, 4)), np.zeros((3, 3)), np.zeros((12, 12)), np.zeros((4, 4)), np.zeros((3, 3))]; has = blk not in (0, '0', None)
    if has:                                                                          # desk 5's T - 1 (mk_v27b.py): node rows 11, 10, 9, 8, half rows 11, 10, 9
        J = json.load(open(blk)); B = {q: np.array(J['blocks'][q][1])*J['scale'][q] for q in J['blocks']}; own = lambda k, r: np.array([cf[k, i, xb+2]/dt for i in r]); rn, rh = (11, 10, 9, 8), (11, 10, 9); K0 = lambda q: q['r']*(q['p']**2-4/3*q['s']**2)
        sq = lambda d: np.sqrt(np.outer(d, d)); qs = (r_, r_, s_, s_); us = [U[0] if q is s_ else U[1] for q in qs]; dm = np.array([u['mu']/(q['r']*q['s']**2) for u, q in zip(us, qs)]); d3 = np.array([dm[0], np.sqrt(dm[0]*dm[3]), dm[3]]); CL = B['Cz']@B['L']; A = B['L'].T@CL; E_ = A+B['X']; C = np.block([[E_, E_-2*B['Y'], CL.T], [E_-2*B['Y'], E_, CL.T], [CL, CL, B['Cz']]]); P_, S_ = np.zeros((12, 12)), np.zeros((12, 12))
        for i, (u, q) in enumerate(zip(us, qs)):                                      # scaled to M_U separately in volume and shear, so that the block stays symmetric
            ii = np.ix_([i, i+4, i+8], [i, i+4, i+8]); P_[ii] = u['P']-2*u['mu']+2*u['mu']*np.eye(3); a = np.sqrt((u['P']-4/3*u['mu'])/K0(q)); S_[ii] = (a-np.sqrt(dm[i]))/3+np.sqrt(dm[i])*np.eye(3)
        D = [B['Bx']/own(0, rn), B['Bz']/own(2, rh), S_@C@S_@np.linalg.inv(P_), B['Y']*sq(dm)/own(5, rn), B['Cs']*sq(d3)/own(6, rh)]; D = [q-np.eye(len(q)) for q in D]
    i0 = int(round((xs-x0)/h)); L = []; vol = h*h*dh[0]/h; bs = lambda c, z, x: cf[{0: 0, 1: 1, 2: 2}[c], z, x]                          # source list: field, x, z, weight, power of k; vz(0) row = RZ (desk 1), force = its transpose
    if src == 'z':
        L += [(2, i0, m, RZ[m]/wz[m]*bs(2, m, i0)/vol, 0) for m in range(3)]
        for m in (0, 1): L += [(0, i0+o, m, RZ[3+m]*w/wx[m]*bs(0, m, i0+o)/vol, 0) for q, a in enumerate(C8) for o, w in ((q, a), (-1-q, -a))]+[(1, i0, m, h*RZ[3+m]/wx[m]*bs(1, m, i0)/vol, 1)]
    else: c = 'xy'.index(src); L += [(c, i0, 0, 1.5/wx[0]*bs(c, 0, i0)/vol, 0), (c, i0, 1, -.5/wx[1]*bs(c, 1, i0)/vol, 0)]
    I = lambda k: k[:KI, :]; ops = dict(Mn=Mn, Mh=Mh, Gx=Gx, Gz=Gz)
    return dict(locals())
def tab(M, KI):
    """rows of 8 consecutive weights + one single weight: c0..c7, extra, offset, extra offset (relative to the row)"""
    o = np.zeros((KI, 11))
    for j in range(KI):
        r = np.nonzero(np.abs(M[j]) > 1e-14)[0]
        if not len(r): o[j, 9] = 0; continue
        a = int(r[0]); e = [i for i in r if i > a+7]; assert len(e) <= 1 and r[-1] < KI+2, (j, r)
        if e: assert j < 8; o[j, 8] = M[j, e[0]]; o[j, 10] = e[0]-j
        a = min(a, KI+2-8); o[j, :8] = [M[j, i] if i not in e else 0 for i in range(a, a+8)]; o[j, 9] = a-j
    return o
def write(name, m):
    KI, n, H = m['KI'], m['n'], m['H']; c4 = np.zeros((n, n))
    for M, hf in ((m['Mn'], 0), (m['Gz'], 0), (m['Mh'], 1), (m['Gx'], 1)):             # coarse rows must be the plain 4-point stencil
        for j in range(KI, n):
            r = np.zeros(n)
            for q, a in enumerate(C4):
                for i, w in ((j+1+q-hf, a), (j-q-hf, -a)):
                    if 0 <= i < n: r[i] += w/H
            assert np.abs(r-M[j]).max() < 1e-9, (hf, j)
    P = np.zeros((2, m['nx'], 5)); Qt = np.zeros((2, m['ncx'], 13))
    for k in (0, 1):
        for A, B, w in ((m['PQ'][k][0], P, 4), (m['PQ'][k][1], Qt, 12)):
            for i in range(len(A)): a = min(int(np.nonzero(A[i])[0][0]), A.shape[1]-w); B[k, i, 0] = a; B[k, i, 1:] = A[i, a:a+w]; assert abs(B[k, i, 1:].sum()-A[i].sum()) < 1e-12
    iv = m['inv']; f = open(name, 'wb'); np.array([m['nx'], KI, m['ncx'], m['nc'], m['W'], m['W']//m['R'], m['WB'], m['lut'].shape[1], m['xb'], len(m['L']), m['xv'], m['nzv'], int(m['has']), int(m['i0']), 0, 0], 'i4').tofile(f)
    wl = 2*np.pi*np.array([4.81, 32.41]); bl = np.exp(-wl*m['dt'])
    for a in ([1/m['h'], 1/H, m['dt'], *bl], [tab(m[q], KI) for q in ('Mn', 'Mh', 'Gx', 'Gz')], (m['wn']/m['wx'])[:KI], m['qa'], m['qb'], m['qz'], FQ, m['lut'].T, m['cx'][1], m['cx'][0], m['cz'], P, Qt, m['nuc'], *m['D'], RZ, m['L'], iv): np.asarray(a, 'f8').tofile(f)
if __name__ == '__main__':
    k = {}
    for a in sys.argv[2:]:
        q, v = a.split('='); k[q] = v if q in ('src', 'blk') else int(v) if q in ('nx', 'W', 'WB', 'Q', 'KI') else float(v)
    m = model(**k); write(sys.argv[1], m); print('nx %d x %d fine, %d x %d coarse, z_I %.1f m, bottom %.1f m, %d classes, %.1f k points' % (m['nx'], m['KI'], m['ncx'], m['nc'], m['zI'], m['zb'], m['lut'].shape[1], (m['nx']*m['KI']+m['ncx']*m['nc'])/1e3))
