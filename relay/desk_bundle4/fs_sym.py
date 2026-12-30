"""fs_sym.py -- symmetric free surface for the staggered 4th-order z grid (desk chat D2, 30.12.2026). numpy only; `python fs_sym.py` = self-test.
Grid as W-AFDA: surface z = 0 on the vz / txz / tyz plane j = 0 (z = j h); vx, vy, txx, tyy, tzz, txy at z = (j + 1/2) h. Below the listed rows: SO4.
 ezz[j] = sum GZ[j,m] vz[m] / h                               j = 0..2     exx, eyy, exy: unchanged
 exz[j] = sum GX[j-1,m] vx[m] / h + sum Q[j-1,m] dx vz[m]      j = 1..3     (eyz: vy, dy); txz[0] = tyz[0] = 0
 rho dt vx[m] = ( WN[m] (dx txx + dy txy)[m] - sum_j GX[j-1,m] WH[j] txz[j] / h ) / WX[m]            (vy alike)
 rho dt vz[m] = ( sum_j Q[j-1,m] WH[j] (dx txz + dy tyz)[j] - sum_j GZ[j,m] WN[j] tzz[j] / h ) / WZ[m]
Stresses pointwise with the local moduli. rows() gives the four z-operators as plain row tables. Fitted for vp/vs = 2, omega h / vs = 0.08 ... 1.6."""
import numpy as np
GZ = np.array([[-1.2177734836, 0.9599136132, 0.1284696997, 0.1532053964, -0.0238152257],
      [0.1329062125, -1.0581751755, 1.0085129446, -0.0905952907, 0.0073513091],
      [-0.0814051330, 0.1053860382, -1.1050780464, 1.1162409250, -0.0351437838]])
GX = np.array([[-0.9794455163, 1.0681801344, -0.1303874632, 0.0527245492, -0.0110717041],
      [0.0290219355, -1.1008932574, 1.1126482305, -0.0381749244, -0.0026019842],
      [0.0060422254, 0.0331030594, -1.1226303836, 1.1219387212, -0.0384536224]])
Q = np.array([[0.2489801911, 0.7165691199, 0.0024264825, 0.0320242065, 0.0000000000],
      [-0.0303315505, 0.0291857192, 0.9997238372, 0.0014219941, 0.0000000000],
      [-0.0004978579, 0.0000000000, -0.0098795634, 1.0149786973, -0.0046012760]])
WN, WH, WX, WZ = np.array([[0.9615501576, 1.0442451581, 1.0031576750, 0.9977853203],
      [0.0000000000, 1.3361742629, 0.9782547761, 0.9958741616],
      [0.9606155533, 1.0381259516, 1.0105348060, 0.9958433189],
      [0.5166600715, 0.9663299454, 1.0218107597, 0.9997141870]])
# surface values: vz(0) = RZ . (vz0, vz1, vz2, h dx vx0 + h dy vy0), vx(0) = RX . (vx0, vx1, h dx vz0); vz0 alone is up to 31 % wrong at 20 Hz.
# surface forces: exact transpose, i.e. dt v[m] += R[m] F / (rho h^3 W[m]) with W = WZ for vz rows, WX for vx / vy rows, and -h dx / -h dy of the last weight
RZ, RX = np.array([0.63, 0.58, -0.21, 0.12]), np.array([1.25, -0.25, -0.25])
def ops(n):
    """dense operators (h = 1): Gz, Gx (row = where the strain lives), Qz, weights"""
    Gz, Gx, Qz = np.zeros((n, n)), np.zeros((n, n)), np.eye(n); w = np.ones((4, n)); w[:, :4] = WN, WH, WX, WZ
    for j in range(n):
        for m, c in ((0, 9/8), (1, -1/24)):
            for M, a, b in ((Gz, j + m + 1, j - m), (Gx, j + m, j - m - 1)):
                if 0 <= a < n: M[j, a] += c
                if 0 <= b < n: M[j, b] -= c
    Gz[:3] = 0; Gz[:3, :5] = GZ; Gx[:4] = 0; Gx[1:4, :5] = GX; Qz[:4] = 0; Qz[1:4, :5] = Q; return Gz, Gx, Qz, w
def rows(n=12):
    """weights to code, h = 1: dvz -> ezz, dvx -> exz (+ q on dx vz), txz -> dt vx, tzz -> dt vz, q-weights on (dx txz + dy tyz) -> dt vz, factor on (dx txx + dy txy)"""
    Gz, Gx, Qz, (wn, wh, wx, wz) = ops(n); T = lambda A, a, b: -(A.T*a)/b[:, None]
    return dict(ezz_vz=Gz, exz_vx=Gx, exz_dxvz=Qz, vx_txz=T(Gx, wh, wx), vz_tzz=T(Gz, wn, wz), vz_dxtxz=-T(Qz, wh, wz), vx_dx=wn/wx)
def K(k, n, vp, vs, rho, h):
    Gz, Gx, Qz, (wn, wh, wx, wz) = ops(n); E, Z = np.eye(n), np.zeros((n, n)); mu = rho*vs**2; P = rho*vp**2; la = P - 2*mu
    ez, ex, es = np.hstack([Z, Gz/h]), np.hstack([k*E, Z]), np.hstack([Gx/h, -k*Qz]); r = 1/np.sqrt(rho*np.r_[wx, wz])
    A = (ez.T*wn) @ (P*ez + la*ex) + (ex.T*wn) @ (P*ex + la*ez) + mu*(es.T*wh) @ es; return A*r*r[:, None]
if __name__ == '__main__':
    h, vp, vs, rho, cR, n = 2.5, 400., 200., 1800., 186.50518118623097, 60
    print('Rayleigh lag, ms at 600 m, h 2.5, vs 200:')
    for f in (8, 10, 12, 16, 20):
        g = lambda k: np.sqrt(np.linalg.eigvalsh(K(k, n, vp, vs, rho, h))[0])/2/np.pi - f; a, b = 2*np.pi*f/cR*np.array([.999, 1.001]); fa, fb = g(a), g(b)
        for _ in range(8):
            if abs(fb) < 1e-10: break
            a, fa, b = b, fb, b - fb*(b - a)/(fb - fa); fb = g(b)
        print('%3d Hz %7.2f' % (f, 600*(b/(2*np.pi*f) - 1/cR)*1e3))
    print('omega_max / uniform 1D bound', np.sqrt(np.linalg.eigvalsh(K(0., n, vp, vs, rho, h))[-1])/(vp/h*2*(9/8 + 1/24)))
