"""fs_sym_recip.py -- RECIP silt (vp/vs 2.5), as fs_sym.py: symmetric free surface for the staggered 4th-order z grid (desk chat D2, 30.12.2026). numpy only; `python fs_sym_recip.py` = self-test.
Grid as W-AFDA: surface z = 0 on the vz / txz / tyz plane j = 0 (z = j h); vx, vy, txx, tyy, tzz, txy at z = (j + 1/2) h. Below the listed rows: SO4.
 ezz[j] = sum GZ[j,m] vz[m] / h                               j = 0..2     exx, eyy, exy: unchanged
 exz[j] = sum GX[j-1,m] vx[m] / h + sum Q[j-1,m] dx vz[m]      j = 1..3     (eyz: vy, dy); txz[0] = tyz[0] = 0
 rho dt vx[m] = ( WN[m] (dx txx + dy txy)[m] - sum_j GX[j-1,m] WH[j] txz[j] / h ) / WX[m]            (vy alike)
 rho dt vz[m] = ( sum_j Q[j-1,m] WH[j] (dx txz + dy tyz)[j] - sum_j GZ[j,m] WN[j] tzz[j] / h ) / WZ[m]
Stresses pointwise with the local moduli. rows() gives the four z-operators as plain row tables. Fitted for vp/vs = 2.5, omega h / vs = 0.08 ... 1.6."""
import numpy as np
GZ = np.array([[-1.2650045934, 1.1069400988, 0.0549590115, 0.1240954602, -0.0209899771],
      [0.0629700139, -1.0164678947, 1.0365894337, -0.0881967260, 0.0051051731],
      [-0.0282628051, 0.0418290927, -1.0924031035, 1.1146172236, -0.0357804077]])
GX = np.array([[-0.9764412388, 1.0701152833, -0.1348919827, 0.0496997566, -0.0084818184],
      [0.0237712336, -1.0956310595, 1.1140184700, -0.0389264135, -0.0032322306],
      [0.0074213433, 0.0322516038, -1.1231801194, 1.1217271433, -0.0382199710]])
Q = np.array([[0.2320764508, 0.7404615740, 0.0030179217, 0.0244440535, 0.0000000000],
      [-0.0332929369, 0.0257946894, 1.0080823044, -0.0005840569, 0.0000000000],
      [-0.0005326267, 0.0000000000, -0.0100025728, 1.0151826744, -0.0046474749]])
WN, WH, WX, WZ = np.array([[0.9575995250, 1.0468465989, 1.0025475853, 0.9979005348],
      [0.0000000000, 1.3373076046, 0.9808714204, 0.9955777864],
      [0.9558853423, 1.0414322643, 1.0092256530, 0.9960787202],
      [0.5202447206, 0.9614154223, 1.0217512296, 0.9998564416]])
# surface values: vz(0) = RZ . (vz0, vz1, vz2, h dx vx0 + h dy vy0, h dx vx1 + h dy vy1), vx(0) = RX . (vx0, vx1, h dx vz0). *B: with the vp 500 base blocks.
# surface forces: exact transpose, i.e. dt v[m] += R[m] F / (rho h^3 W[m]) with W = WZ for vz rows, WX for vx / vy rows, and -h dx / -h dy of the dx / dy weights
RZ, RX = np.array([0.573, 0.677, -0.251, 0.306, -0.129]), np.array([1.139, -0.139, 0.267])
RZB, RXB = np.array([0.588, 0.737, -0.324, 0.307, -0.209]), np.array([1.135, -0.135, 0.270])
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
    h, vp, vs, rho, cR, n = 2.5, 500., 200., 1800., 188.57152023219, 60
    print('Rayleigh lag, ms at 600 m, h 2.5, vs 200:')
    for f in (8, 10, 12, 16, 20):
        g = lambda k: np.sqrt(np.linalg.eigvalsh(K(k, n, vp, vs, rho, h))[0])/2/np.pi - f; a, b = 2*np.pi*f/cR*np.array([.999, 1.001]); fa, fb = g(a), g(b)
        for _ in range(8):
            if abs(fb) < 1e-10: break
            a, fa, b = b, fb, b - fb*(b - a)/(fb - fa); fb = g(b)
        print('%3d Hz %7.2f' % (f, 600*(b/(2*np.pi*f) - 1/cR)*1e3))
    print('omega_max / uniform 1D bound', np.sqrt(np.linalg.eigvalsh(K(0., n, vp, vs, rho, h))[-1])/(vp/h*2*(9/8 + 1/24)))
