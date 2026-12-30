"""fs_sym8_recip.py -- as fs_sym_recip.py for the SO8 minimax z stencil: symmetric free surface for the staggered z grid (desk chat D2, 30.12.2026). numpy only; `python fs_sym8_recip.py` = self-test.
Grid as W-AFDA: surface z = 0 on the vz / txz / tyz plane j = 0 (z = j h); vx, vy, txx, tyy, tzz, txy at z = (j + 1/2) h. Below the listed rows: SO8 minimax.
 ezz[j] = sum GZ[j,m] vz[m] / h                               j = 0..2     exx, eyy, exy: unchanged
 exz[j] = sum GX[j-1,m] vx[m] / h + sum Q[j-1,m] dx vz[m]      j = 1..3     (eyz: vy, dy); txz[0] = tyz[0] = 0
 rho dt vx[m] = ( WN[m] (dx txx + dy txy)[m] - sum_j GX[j-1,m] WH[j] txz[j] / h ) / WX[m]            (vy alike)
 rho dt vz[m] = ( sum_j Q[j-1,m] WH[j] (dx txz + dy tyz)[j] - sum_j GZ[j,m] WN[j] tzz[j] / h ) / WZ[m]
Stresses pointwise with the local moduli. rows() gives the four z-operators as plain row tables. Fitted for vp/vs = 2.5, omega h / vs = 0.08 ... 1.6."""
import numpy as np
GZ = np.array([[-1.3078413431, 1.2494922299, -0.0393781521, 0.1515032131, -0.0823213163, 0.0285453685],
      [0.0696226326, -1.0977548249, 1.0950881051, -0.0679540795, 0.0032922595, -0.0022940928],
      [-0.0119283511, 0.0975691668, -1.2295302939, 1.2264982156, -0.0962704774, 0.0153067400]])      # columns 0..5; the last row of GZ and GX has one more SO8 weight, -0.001645 in column 6 (kept from ops())
GX = np.array([[-1.0412797417, 1.1199650538, -0.1015386619, 0.0180151458, 0.0046115239, 0.0002266801],
      [0.0867632739, -1.2056892432, 1.2079014871, -0.0994796488, 0.0139053689, -0.0034012379],
      [-0.0289621435, 0.1064413110, -1.2158508883, 1.2173283557, -0.0918203752, 0.0145087403]])
Q = np.array([[0.1551533567, 0.8939136177, -0.0759019298, 0.0268349554, 0.0000000000],
      [-0.0444624292, 0.0113856715, 1.0219921695, 0.0110845882, 0.0000000000],
      [0.0031299563, 0.0000000000, 0.0194557177, 0.9686774362, 0.0087368898]])
WN, WH, WX, WZ = np.array([[1.0148128698, 0.9963461280, 1.0026908228, 1.0010245625],
      [0.0000000000, 1.2332962177, 1.0074065393, 0.9990599951],
      [1.0029629204, 1.0016219809, 1.0005758197, 1.0022917269],
      [0.4886320857, 0.9563699853, 1.0658850124, 0.9928885974]])
C8 = (1.216774, -0.093006, 0.014743, -0.001645)
# vz(0) = RZ . (vz0, vz1, vz2, h (dx vx0 + dy vy0), h (dx vx1 + dy vy1)); RZB with the vp 500 base blocks. Surface force: exact transpose, see fs_sym_recip.py
RZ, RZB = np.array([1.270, -0.231, -0.039, -0.078, 0.043]), np.array([0.993, 0.109, -0.103, 0.097, -0.016])
def ops(n):
    """dense operators (h = 1): Gz, Gx (row = where the strain lives), Qz, weights"""
    Gz, Gx, Qz = np.zeros((n, n)), np.zeros((n, n)), np.eye(n); w = np.ones((4, n)); w[:, :4] = WN, WH, WX, WZ
    for j in range(n):
        for m, c in enumerate(C8):
            for M, a, b in ((Gz, j + m + 1, j - m), (Gx, j + m, j - m - 1)):
                if 0 <= a < n: M[j, a] += c
                if 0 <= b < n: M[j, b] -= c
    Gz[:3, :6] = GZ; Gx[0] = 0; Gx[1:4, :6] = GX; Qz[:4] = 0; Qz[1:4, :5] = Q; return Gz, Gx, Qz, w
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
    print('omega_max / uniform 1D bound', np.sqrt(np.linalg.eigvalsh(K(0., n, vp, vs, rho, h))[-1])/(vp/h*2*sum(map(abs, C8))))
