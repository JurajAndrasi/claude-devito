// E19 (desk 2): 2.5D production kernel: one (x, z) problem per k_y, all with the stage-1 numerics.  Tables: python mk_ky_model.py full.bin
//   nvcc -O3 -arch=sm_121 ky2d.cu -o ky2d -lcublas && ./ky2d full.bin                      batch scan (ns/pt, ms/step for 446 columns), then the y sponge
//   ./ky2d full.bin run out.bin K kmax steps B every kfine c amp fp psc                     run with a Ricker point source; T(k) = c / k, coarse grid only for k < kfine, y sponge if amp > 0, fp16 scale psc (2.7e11 for the unit source);
//                                                                                         writes surface vx, vy, vz [time][component][k][x] every 10 steps, and all fields if K < 9
// Per step and batch 4 launches: pre<0> (sigma transfer at z_I, surface row, viscosity, base blocks of sigma), vel, pre<1> (the same for v), sig; + source / receivers when needed.
// Even fields vx vz sxx syy szz sxz ~ cos(k y), odd vy sxy syz ~ sin(k y); d/dy -> -k / +k.  Q: both mechanisms in every point (fp16), no pattern.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
#ifndef HOST_TEST
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
typedef float R; typedef __half H;
__device__ __forceinline__ float rd(H a) { return __half2float(a); }
__device__ __forceinline__ H wr(float a) { return __float2half(a); }
#endif
enum { VX, VZ, XX, YY, ZZ, XZ, VY, XY, YZ };                                                                                        // 0-5 even, 6-8 odd
enum { NT = 128 };
struct M {
  int X, N, CX, NC, W, WC, WB, ncl, XB, ns, XV, ZV, blk, i0, r0, r1;                                                               // header of the table file
  int B, sf, sc, SW, SC, mix; long pf, pc, oc, of, ox, oz, pk, zf, zk, sb; R ih, iH, dt, b1, b2, ps;                                // batch, strides, offsets in a column
  R *f, *k, *scr; H *z; const R *zt, *fx, *qa, *qb, *qz, *FQ, *lut, *cx, *cc, *cz, *P, *Q, *nu, *Dx, *Dz, *Dn, *Dy, *Ds, *RZ, *L; const unsigned char *id;
};
__device__ __forceinline__ R *Fp(const M &g, int k, int c, int z, int x) { return g.f + k*g.pk + c*g.pf + (long) z*g.sf + x + 4; }        // fine row z (0 .. N+1; N, N+1 = coarse values)
__device__ __forceinline__ R *Cp(const M &g, int k, int c, int z, int x) { return g.f + k*g.pk + g.oc + c*g.pc + (long) (z + 2)*g.sc + x + 4; }   // coarse row z (-2 .. NC+1)
__device__ __forceinline__ R D8(const R *f, int s) { return R(1.216774)*(f[s] - f[0]) - R(0.093006)*(f[2*s] - f[-s]) + R(0.014743)*(f[3*s] - f[-2*s]) - R(0.001645)*(f[4*s] - f[-3*s]); }  // to + 1/2
__device__ __forceinline__ R D4(const R *f, int s) { return R(1.125)*(f[s] - f[0]) - R(1./24.)*(f[2*s] - f[-s]); }
__device__ __forceinline__ R zs(const R *f, const R *t, int s, bool top)                                                                  // z derivative of row tables (surface, blend, stretching, z_I)
{ const R *p = f + (int) t[9]*s; R d = t[0]*p[0] + t[1]*p[s] + t[2]*p[2*s] + t[3]*p[3*s] + t[4]*p[4*s] + t[5]*p[5*s] + t[6]*p[6*s] + t[7]*p[7*s]; if (top) d += t[8]*f[(int) t[10]*s]; return d; }
__device__ __forceinline__ R cp(R d, R *ps, const R *ab, int x, int X, int W, int SW)                                                    // CPML memory in x, slab storage
{ const int s = x < W ? x : x - (X - SW - W); if (x >= W && x < X - SW) return d; const R p = ab[1]*ps[s] + ab[0]*d; ps[s] = p; return d + p; }
__device__ __forceinline__ R cq(R d, R *ps, const R *ab) { const R p = ab[1]*ps[0] + ab[0]*d; ps[0] = p; return d + p; }
#define PSF(c) (g.f + k*g.pk + g.ox + (long) ((c)*g.N + z)*2*g.SW)
#define PSC(c) (g.f + k*g.pk + g.ox + 12l*g.N*g.SW + (long) ((c)*g.NC + z)*2*g.SC)
#define PSZ(c) (g.f + k*g.pk + g.oz + (long) ((c)*g.WB + z - g.NC + g.WB)*g.CX + x)
#define SCR(r) (g.scr + ((long) b*36 + (r))*g.X + x)
#define POINT const int nf = g.X*g.N, nc = g.r0 ? g.CX*g.NC : 0, n = (int) (blockIdx.x*NT + threadIdx.x); if (n >= g.B*(nf + nc)) return; \
  const bool fine = n < g.B*nf; const int X = fine ? g.X : g.CX, m = fine ? n : n - g.B*nf, x = m % X, j = m / X, Z = fine ? g.N : g.NC, z = j % Z, b = j / Z, k = g.r1 + b; const R q = g.k[k]; \
  const R *u = g.lut + 18*g.id[(fine ? 0 : nf) + z*X + x];
#define BLK (g.blk && x >= g.XB && z >= 8 && z <= 11)
__global__ void vel(M g)
{
  POINT; R ax, ay, az;
  if (fine) {
    const R *f[9]; for (int c = 2; c < 9; c++) f[c] = Fp(g, k, c, z, x); const int s = g.sf; const R *c = g.cx + 4*x, *t = g.zt + 11*z, *t2 = t + 11*g.N; const bool top = z < 8;
    ax = g.fx[z]*(cp(D8(f[XX], 1)*g.ih, PSF(0), c + 2, x, X, g.W, g.SW) + q*f[XY][0]) + zs(f[XZ], t, s, top);
    ay = g.fx[z]*(cp(D8(f[XY] - 1, 1)*g.ih, PSF(1), c, x, X, g.W, g.SW) - q*f[YY][0]) + zs(f[YZ], t, s, top);
    az = g.qa[z]*(cp(D8(f[XZ] - 1, 1)*g.ih, PSF(2), c, x, X, g.W, g.SW) + q*f[YZ][0]) + zs(f[ZZ], t2, s, top);
    if (z < 4) az += g.qb[z]**SCR(0);
  } else {
    const R *f[9]; for (int c = 2; c < 9; c++) f[c] = Cp(g, k, c, z, x); const int s = g.sc; const R *c = g.cc + 4*x; R d0 = D4(f[XZ], s)*g.iH, d1 = D4(f[YZ], s)*g.iH, d2 = D4(f[ZZ] - s, s)*g.iH;
    if (z >= g.NC - g.WB) { const R *e = g.cz + 4*(z - g.NC + g.WB); d0 = cq(d0, PSZ(0), e); d1 = cq(d1, PSZ(1), e); d2 = cq(d2, PSZ(2), e + 2); }
    ax = cp(D4(f[XX], 1)*g.iH, PSC(0), c + 2, x, X, g.WC, g.SC) + q*f[XY][0] + d0;
    ay = cp(D4(f[XY] - 1, 1)*g.iH, PSC(1), c, x, X, g.WC, g.SC) - q*f[YY][0] + d1;
    az = cp(D4(f[XZ] - 1, 1)*g.iH, PSC(2), c, x, X, g.WC, g.SC) + q*f[YZ][0] + d2;
  }
  ax *= u[0]; ay *= u[1]; az *= u[2];
  if (fine && x >= g.XV && z < g.ZV) { const int w = z*(X - g.XV) + x - g.XV, nv = g.ZV*(X - g.XV); const R *l = g.scr + g.sb + (long) b*3*nv + w, *v = g.nu + w; ax += v[0]*l[0]; ay += v[nv]*l[nv]; az += v[2*nv]*l[2*nv]; }
  if (fine && BLK) { const int r = 11 - z; *SCR(2 + r) = ax; *SCR(6 + r) = ay; if (r < 3) *SCR(10 + r) = az; }
  if (fine) { *Fp(g, k, VX, z, x) += ax; *Fp(g, k, VY, z, x) += ay; *Fp(g, k, VZ, z, x) += az; } else { *Cp(g, k, VX, z, x) += ax; *Cp(g, k, VY, z, x) += ay; *Cp(g, k, VZ, z, x) += az; }
}
__global__ void sig(M g)
{
  POINT; R e[6];                                                                                                                       // xx yy zz | xy xz yz
  if (fine) {
    const R *vx = Fp(g, k, VX, z, x), *vy = Fp(g, k, VY, z, x), *vz = Fp(g, k, VZ, z, x); const int s = g.sf; const R *c = g.cx + 4*x, *t = g.zt + 11*(2*g.N + z), *t2 = t + 11*g.N; const bool top = z < 8;
    e[0] = cp(D8(vx - 1, 1)*g.ih, PSF(3), c, x, X, g.W, g.SW); e[1] = q*vy[0]; e[2] = zs(vz, t2, s, top);
    e[3] = cp(D8(vy, 1)*g.ih, PSF(4), c + 2, x, X, g.W, g.SW) - q*vx[0];
    e[4] = g.qz[z]*cp(D8(vz, 1)*g.ih, PSF(5), c + 2, x, X, g.W, g.SW) + zs(vx, t, s, top); e[5] = -g.qz[z]*q*vz[0] + zs(vy, t, s, top);
    if (z == 1) { e[4] += *SCR(0); e[5] += *SCR(1); }
  } else {
    const R *vx = Cp(g, k, VX, z, x), *vy = Cp(g, k, VY, z, x), *vz = Cp(g, k, VZ, z, x); const int s = g.sc; const R *c = g.cc + 4*x; R d0 = D4(vx - s, s)*g.iH, d1 = D4(vy - s, s)*g.iH, d2 = D4(vz, s)*g.iH;
    if (z >= g.NC - g.WB) { const R *a = g.cz + 4*(z - g.NC + g.WB); d0 = cq(d0, PSZ(3), a + 2); d1 = cq(d1, PSZ(4), a + 2); d2 = cq(d2, PSZ(5), a); }
    e[0] = cp(D4(vx - 1, 1)*g.iH, PSC(3), c, x, X, g.WC, g.SC); e[1] = q*vy[0]; e[2] = d2; e[3] = cp(D4(vy, 1)*g.iH, PSC(4), c + 2, x, X, g.WC, g.SC) - q*vx[0];
    e[4] = cp(D4(vz, 1)*g.iH, PSC(5), c + 2, x, X, g.WC, g.SC) + d0; e[5] = d1 - q*vz[0];
  }
  R y[2][6];                                                                                                                           // two mechanisms: z <- b z + (1 - b) e, stress uses the mean of old and new
  const long pz = fine ? nf : g.CX*g.NC; H *h = g.z + k*g.zk + (fine ? 0 : g.zf) + z*X + x; const R ps = g.ps, ip = 1/ps;
  for (int l = 0; l < 2; l++) { const R a = l ? g.b2 : g.b1; for (int c = 0; c < 6; c++) { const R o = rd(h[(l*6 + c)*pz])*ip, w = a*o + (1 - a)*e[c]; h[(l*6 + c)*pz] = wr(w*ps); y[l][c] = R(0.5)*(o + w); } }
  R d[6]; const R tr = u[3]*(e[0] + e[1] + e[2]) - u[8]*(y[0][0] + y[0][1] + y[0][2]) - u[9]*(y[1][0] + y[1][1] + y[1][2]);
  for (int c = 0; c < 3; c++) { d[c] = tr + u[4]*e[c] - u[10]*y[0][c] - u[11]*y[1][c]; d[3 + c] = u[5 + c]*e[3 + c] - u[12 + 2*c]*y[0][3 + c] - u[13 + 2*c]*y[1][3 + c]; }
  if (fine && z == 0) d[4] = d[5] = 0;
  const int F[6] = {XX, YY, ZZ, XY, XZ, YZ};
  if (fine && BLK) { const int r = 11 - z; for (int c = 0; c < 4; c++) *SCR(13 + 4*c + r) = d[c]; if (r < 3) { *SCR(29 + r) = d[4]; *SCR(32 + r) = d[5]; } }
  for (int c = 0; c < 6; c++) *(fine ? Fp(g, k, F[c], z, x) : Cp(g, k, F[c], z, x)) += d[c];
}
template<int S> __global__ void pre(M g)                                                                                                // S 0: before vel, 1: before sig
{
  const int nv = S ? 0 : g.ZV*(g.X - g.XV), a1 = g.r0 ? 6*g.X : 0, a2 = a1 + (g.r0 ? 6*g.CX : 0), a3 = a2 + g.X, a4 = a3 + (g.mix ? g.X - g.XB : 0), a5 = a4 + 3*nv;
  const int n = (int) (blockIdx.x*NT + threadIdx.x); if (n >= g.B*a5) return; const int b = n / a5, i = n % a5, k = g.r1 + b; const R q = g.k[k];
  const int F[3] = {S ? VX : XZ, S ? VY : YZ, S ? VZ : ZZ};
  if (i < a1) {                                                                                                                         // fine rows N, N + 1 <- coarse rows 0, 1
    const int x = i % g.X, r = i / g.X, c = r % 3, z = r / 3; const R *p = g.P + 5*((c == 0)*g.X + x), *f = Cp(g, k, F[c], z, (int) p[0]); *Fp(g, k, F[c], g.N + z, x) = p[1]*f[0] + p[2]*f[1] + p[3]*f[2] + p[4]*f[3];
  } else if (i < a2) {                                                                                                                  // coarse rows -2, -1 <- fine rows N - 2, N - 1 (P^T / R)
    const int m = i - a1, x = m % g.CX, r = m / g.CX, c = r % 3, z = r / 3 - 2; const R *p = g.Q + 13*((c == 0)*g.CX + x), *f = Fp(g, k, F[c], g.N + z, (int) p[0]); R s = 0; for (int j = 0; j < 12; j++) s += p[1 + j]*f[j]; *Cp(g, k, F[c], z, x) = s;
  } else if (i < a3) {                                                                                                                  // surface: row 1 of (d_x + d_y) that mixes rows (desk 1)
    const int x = i - a2, X = g.X; const R *c = g.cx + 4*x; auto D = [&](const R *f, int z, int p, const R *ab) { const R d = D8(f, 1)*g.ih; if (x >= g.W && x < X - g.SW) return d; return d + ab[1]*PSF(p)[x < g.W ? x : x - (X - g.SW - g.W)] + ab[0]*d; };
    if (S) { R s = 0, t = 0; for (int z = 0; z < 4; z++) { const R *f = Fp(g, k, VZ, z, x); s += g.FQ[z]*D(f, z, 5, c + 2); t -= g.FQ[z]*q*f[0]; } *SCR(0) = s; *SCR(1) = t; }
    else *SCR(0) = D(Fp(g, k, XZ, 1, x) - 1, 1, 2, c) + q**Fp(g, k, YZ, 1, x);
  } else if (i < a4) {                                                                                                                  // base blocks: increments of 4 node / 3 half rows mixed (desk 5, mk_v27b.py)
    const int x = i - a3 + g.XB; auto mx = [&](int c, int r0, int n, const R *T) { for (int a = 0; a < n; a++) { R s = 0; for (int j = 0; j < n; j++) s += T[a*n + j]**SCR(r0 + j); *Fp(g, k, c, 11 - a, x) += s; } };
    if (S) { mx(VX, 2, 4, g.Dx); mx(VY, 6, 4, g.Dx); mx(VZ, 10, 3, g.Dz); }
    else { R d[12]; for (int j = 0; j < 12; j++) d[j] = *SCR(13 + j); for (int a = 0; a < 12; a++) { R s = 0; for (int j = 0; j < 12; j++) s += g.Dn[a*12 + j]*d[j]; *Fp(g, k, XX + a/4, 11 - a % 4, x) += s; } mx(XY, 25, 4, g.Dy); mx(XZ, 29, 3, g.Ds); mx(YZ, 32, 3, g.Ds); }
  } else {                                                                                                                              // x Laplacian of v in the viscous strip (pml_visc_top)
    const int m = i - a4, c = m / nv, w = m % nv, x = w % (g.X - g.XV) + g.XV, z = w / (g.X - g.XV); const int V[3] = {VX, VY, VZ}; const R *f = Fp(g, k, V[c], z, x); g.scr[g.sb + (long) b*3*nv + m] = f[1] - 2*f[0] + f[-1];
  }
}
__global__ void src(M g, R a) { const int n = blockIdx.x*NT + threadIdx.x; if (n >= g.B*g.ns) return; const int k = g.r1 + n / g.ns; const R *l = g.L + 5*(n % g.ns), q = g.k[k]; const int c[3] = {VX, VY, VZ};
  *Fp(g, k, c[(int) l[0]], (int) l[2], (int) l[1]) += a*l[3]*(l[4] > 0 ? q : 1)*(q == 0 ? 1 : 2); }
__global__ void rec(M g, R *o, int K)                                                                                                   // surface vx, vy (rows 0, 1), vz (desk 1's RZ row) at every x: o[component][k][x]
{ const int n = blockIdx.x*NT + threadIdx.x; if (n >= g.B*g.X) return; const int x = n % g.X, k = g.r1 + n / g.X; const R q = g.k[k], *a = Fp(g, k, VX, 0, x), *b = Fp(g, k, VY, 0, x), *c = Fp(g, k, VZ, 0, x); const int s = g.sf;
  R *p = o + (long) k*g.X + x; const long S = (long) K*g.X; p[0] = R(1.5)*a[0] - R(0.5)*a[s]; p[S] = R(1.5)*b[0] - R(0.5)*b[s];
  p[2*S] = g.RZ[0]*c[0] + g.RZ[1]*c[s] + g.RZ[2]*c[2*s] + g.RZ[3]*(D8(a - 1, 1) + q*b[0]/g.ih) + g.RZ[4]*(D8(a - 1 + s, 1) + q*b[s]/g.ih); }
__global__ void gather(M g, R *a, long i0, int n, int K, bool half, bool back)                                                          // sponge: n values of every column <-> dense matrix a[k][n]
{ const long m = (long) blockIdx.x*NT + threadIdx.x; if (m >= (long) n*K) return; const int k = m / n; const long i = i0 + m % n; if (half) { H *p = g.z + k*g.zk + i; if (back) *p = wr(a[m]); else a[m] = rd(*p); } else { R *p = g.f + k*g.pk + i; if (back) *p = a[m]; else a[m] = *p; } }
#define GO(kern, N, ...) kern<<<dim3((unsigned) (((long) (N) + NT - 1)/NT)), NT>>>(__VA_ARGS__)
struct Sim {
  M g; int K; R *A = 0, *Bf, *Ge, *Go; double dt; std::vector<double> kk;
#ifndef HOST_TEST
  cublasHandle_t cb;
#endif
  Sim(const char *name, int K_, double kmax, int Bmax, double psc) : K(K_)
  {
    FILE *fi = fopen(name, "rb"); if (!fi || fread(&g, 4, 16, fi) != 16) { printf("no table file\n"); exit(1); }
    const int N = g.N, X = g.X, CX = g.CX, NC = g.NC; const long nt[] = {5, 44*N, N, N, N, N, 4, 18*g.ncl, 4*X, 4*CX, 4*g.WB, 10*X, 26*CX, 3*g.ZV*(X - g.XV), 16, 9, 144, 16, 9, 5, 5*g.ns, X*N + CX*NC}; const int na = 22; long tot = 0; for (long a : nt) tot += a;
    std::vector<double> d(tot); if ((long) fread(d.data(), 8, tot, fi) != tot) { printf("table file too short\n"); exit(1); } fclose(fi);
    std::vector<R> r(d.begin(), d.end()); const long nid = nt[na - 1]; std::vector<unsigned char> id(nid); for (long i = 0; i < nid; i++) id[i] = (unsigned char) d[tot - nid + i];
    R *t; unsigned char *ti; cudaMalloc((void **) &t, tot*sizeof(R)); cudaMalloc((void **) &ti, nid); cudaMemcpy(t, r.data(), tot*sizeof(R), cudaMemcpyHostToDevice); cudaMemcpy(ti, id.data(), nid, cudaMemcpyHostToDevice); g.id = ti;
    const R **pp[] = {0, &g.zt, &g.fx, &g.qa, &g.qb, &g.qz, &g.FQ, &g.lut, &g.cx, &g.cc, &g.cz, &g.P, &g.Q, &g.nu, &g.Dx, &g.Dz, &g.Dn, &g.Dy, &g.Ds, &g.RZ, &g.L}; long o = nt[0]; for (int i = 1; i < na - 1; o += nt[i++]) *pp[i] = t + o;
    g.ih = d[0]; g.iH = d[1]; dt = d[2]; g.dt = dt; g.b1 = d[3]; g.b2 = d[4]; g.ps = psc; g.SW = g.W + 1; g.SC = g.WC + 1; g.sf = (X + 8 + 31)/32*32; g.sc = (CX + 8 + 31)/32*32; g.pf = (long) g.sf*(N + 2); g.pc = (long) g.sc*(NC + 4);
    g.oc = 9*g.pf; g.ox = g.oc + 9*g.pc; g.oz = g.ox + 12l*(N*g.SW + NC*g.SC); g.pk = (g.oz + 6l*g.WB*CX + 31)/32*32; g.zf = 12l*X*N; g.zk = (g.zf + 12l*CX*NC + 63)/64*64;
    g.sb = 36l*X*Bmax; const long ns = g.sb + 3l*g.ZV*(X - g.XV)*Bmax; cudaMalloc((void **) &g.f, K*g.pk*sizeof(R)); cudaMalloc((void **) &g.z, K*g.zk*sizeof(H)); cudaMalloc((void **) &g.scr, ns*sizeof(R)); cudaMalloc((void **) &g.k, K*sizeof(R));
    cudaMemset(g.scr, 0, ns*sizeof(R)); std::vector<R> kr(K); for (int i = 0; i < K; i++) { kk.push_back(kmax*i/std::max(K - 1, 1)); kr[i] = kk[i]; } cudaMemcpy(g.k, kr.data(), K*sizeof(R), cudaMemcpyHostToDevice); zero();
#ifndef HOST_TEST
    cublasCreate(&cb);
#endif
  }
  void zero() { cudaMemset(g.f, 0, K*g.pk*sizeof(R)); cudaMemset(g.z, 0, K*g.zk*sizeof(H)); }
  void step(int k0, int B, bool coarse, bool mix, double amp, R *out)                                                                  // one time step of columns k0 .. k0 + B - 1
  {
    M a = g; a.B = B; a.r1 = k0; a.r0 = coarse; a.mix = g.blk && mix; const long np = (long) B*(g.X*g.N + (coarse ? g.CX*g.NC : 0)), h = coarse ? 6*(g.X + g.CX) : 0, xb = g.X - g.XB;
    GO(pre<0>, B*(h + g.X + (a.mix ? xb : 0) + 3l*g.ZV*(g.X - g.XV)), a); GO(vel, np, a); if (amp != 0) GO(src, B*g.ns, a, R(amp)); a.mix = g.blk; GO(pre<1>, B*(h + g.X + (g.blk ? xb : 0)), a); GO(sig, np, a); if (out) GO(rec, B*g.X, a, out, K);
  }
  void flush(int k0, int B) { if (!g.blk) return; M a = g; a.B = B; a.r1 = k0; a.r0 = 0; a.mix = 1; a.XV = a.X; GO(pre<0>, B*(g.X + g.X - g.XB), a); }                // base blocks of the last sigma step
  void sponge(int Ka, double Ly, double y0, double amp)                                                                                // Galerkin form of g(y) <= 1 (desk 3 F11) on the first Ka columns, dense matrix product
  {
    const int C = 1 << 16;
    if (!A) {
      cudaMalloc((void **) &A, (long) C*K*sizeof(R)); cudaMalloc((void **) &Bf, (long) C*K*sizeof(R)); cudaMalloc((void **) &Ge, (long) K*K*sizeof(R)); cudaMalloc((void **) &Go, (long) K*K*sizeof(R)); const int ng = 8*K; std::vector<double> gy(2*ng*2); std::vector<R> E(K*K), O(K*K);
      std::vector<double> c(2*K + 1); for (int m = 0; m <= 2*K; m++) { double s = 0; for (int i = 0; i < ng; i++) { const double y = (i + .5)*Ly/2/ng, a = std::min(1., std::max(0., (y - y0)/(Ly/2 - y0))); s += exp(-amp*a*a)*cos(2*M_PI*m/Ly*y); } c[m] = s/ng; }
      for (int i = 0; i < K; i++) for (int j = 0; j < K; j++) { E[i + j*K] = (c[abs(i - j)] + c[i + j])*(j ? 1 : .5); O[i + j*K] = c[abs(i - j)] - c[i + j]; }          // cos cos and sin sin integrals, column j = new coefficient j
      cudaMemcpy(Ge, E.data(), (long) K*K*sizeof(R), cudaMemcpyHostToDevice); cudaMemcpy(Go, O.data(), (long) K*K*sizeof(R), cudaMemcpyHostToDevice);
    }
    struct Sg { long o, n; bool half, odd; }; std::vector<Sg> v; const long nf = g.X*g.N, nc = g.CX*g.NC, xf = 2l*g.N*g.SW, xc = 2l*g.NC*g.SC, zc = (long) g.WB*g.CX;
    v.push_back({0, 6*g.pf, 0, 0}); v.push_back({6*g.pf, 3*g.pf, 0, 1}); v.push_back({g.oc, 6*g.pc, 0, 0}); v.push_back({g.oc + 6*g.pc, 3*g.pc, 0, 1});
    const bool ox[6] = {0, 1, 0, 0, 1, 0}, oz[6] = {0, 1, 0, 0, 1, 0}, om[6] = {0, 0, 0, 1, 0, 1};                                          // parity of the CPML memories and of the Q memories
    for (int c = 0; c < 6; c++) { v.push_back({g.ox + c*xf, xf, 0, ox[c]}); v.push_back({g.ox + 6*xf + c*xc, xc, 0, ox[c]}); v.push_back({g.oz + c*zc, zc, 0, oz[c]}); }
    for (int l = 0; l < 2; l++) for (int c = 0; c < 6; c++) { v.push_back({(l*6 + c)*nf, nf, 1, om[c]}); v.push_back({g.zf + (l*6 + c)*nc, nc, 1, om[c]}); }
    for (auto &s : v) for (long i = 0; i < s.n; i += C) {
      const int n = (int) std::min((long) C, s.n - i); const R *G = s.odd ? Go : Ge; GO(gather, (long) n*Ka, g, A, s.o + i, n, Ka, s.half, false);
#ifndef HOST_TEST
      const float one = 1, nul = 0; cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, n, Ka, Ka, &one, A, n, G, K, &nul, Bf, n);
#else
      for (int j = 0; j < Ka; j++) for (int m = 0; m < n; m++) { double t = 0; for (int q = 0; q < Ka; q++) t += (double) A[m + (long) q*n]*G[q + (long) j*K]; Bf[m + (long) j*n] = t; }
#endif
      GO(gather, (long) n*Ka, g, Bf, s.o + i, n, Ka, s.half, true);
    }
  }
};
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char **v)
{
  if (c < 2) return 1;
  auto arg = [&](int i, double d) { return c > i ? atof(v[i]) : d; };
  if (c > 3 && !strcmp(v[2], "run")) {
    const int K = (int) arg(4, 8), nt = (int) arg(6, 200), B = std::min(K, (int) arg(7, 6)), ev = (int) arg(8, 100); const double kmax = arg(5, .2), kf = arg(9, 1e9), cT = arg(10, 1e9), am = arg(11, 0), fp = arg(12, 13), psc = arg(13, 1); Sim s(v[1], K, kmax, B, psc);
    const int rs = 10; const long no = 3l*K*s.g.X; R *o; cudaMalloc((void **) &o, no*sizeof(R)*(ev/rs + 1)); std::vector<R> h(no); FILE *fo = fopen(v[3], "wb"); const double Ly = K > 1 ? 2*M_PI*(K - 1)/kmax : 1; long done = 0; double t0 = now();
    for (int n0 = 0; n0 < nt; n0 += ev) {
      const int n1 = std::min(nt, n0 + ev); int Ka = 0; while (Ka < K && (s.kk[Ka] == 0 || s.kk[Ka]*n0*s.dt < cT)) Ka++;                       // T(k) = cT / k: high k_y stop early
      cudaMemset(o, 0, no*sizeof(R)*(ev/rs + 1)); int Kc = 0; while (Kc < Ka && s.kk[Kc] < kf) Kc++;                                           // columns with the coarse grid
      for (int k0 = 0; k0 < Ka;) { const bool co = k0 < Kc; const int b = std::min(B, (co ? Kc : Ka) - k0);
        for (int n = n0; n < n1; n++) { const double a = M_PI*fp*((n + .5)*s.dt - 1.2/fp), w = a*a < 80 ? (1 - 2*a*a)*exp(-a*a) : 0; s.step(k0, b, co, n > n0, w, n % rs ? 0 : o + (n - n0)/rs*no); }
        s.flush(k0, b); done += (long) b*(n1 - n0)*(s.g.X*s.g.N + (co ? s.g.CX*s.g.NC : 0)); k0 += b; }
      if (am > 0) s.sponge(Ka, Ly, .8*Ly/2, am);
      for (int n = n0; n < n1; n++) if (n % rs == 0) { cudaMemcpy(h.data(), o + (n - n0)/rs*no, no*sizeof(R), cudaMemcpyDeviceToHost); fwrite(h.data(), sizeof(R), no, fo); }
    }
    cudaDeviceSynchronize(); t0 = now() - t0; printf("%d steps, %d columns: %.1f s, %.3g point-steps, %.3f ns / point-step\n", nt, K, t0, (double) done, t0*1e9/done);
    if (K < 9) { std::vector<R> f(K*s.g.pk); cudaMemcpy(f.data(), s.g.f, K*s.g.pk*sizeof(R), cudaMemcpyDeviceToHost); fwrite(f.data(), sizeof(R), f.size(), fo); } fclose(fo); return 0;
  }
  const int Kt = 446;
  for (int co = 1; co >= 0; co--) for (int B : {1, 2, 3, 4, 5, 6, 8, 12, 16, 32, 64}) {
    Sim s(v[1], B, .2, B, 1); const int n = 100 + 4000/B; double t0 = 0; for (int i = -20; i < n; i++) { if (!i) { cudaDeviceSynchronize(); t0 = now(); } s.step(0, B, co, 1, i < 100 ? 1 : 0, 0); }
    cudaDeviceSynchronize(); t0 = (now() - t0)/n; const long p = s.g.X*s.g.N + (co ? s.g.CX*s.g.NC : 0); printf("%s %3d columns, %6.1f MB: %.3f ns/pt, %6.2f ms per step for %d columns\n", co ? "both grids" : "fine only ", B, B*(s.g.pk*4. + s.g.zk*2.)/1e6, t0*1e9/(B*p), t0*1e3*Kt/B, Kt); fflush(stdout);
    cudaFree(s.g.f); cudaFree(s.g.z); cudaFree(s.g.scr);
  }
  Sim s(v[1], Kt, .2, 6, 1); s.sponge(Kt, 14000, 5600, .5); cudaDeviceSynchronize(); double t0 = now(); for (int i = 0; i < 5; i++) s.sponge(Kt, 14000, 5600, .5); cudaDeviceSynchronize(); printf("y sponge, %d columns: %.1f ms per call\n", Kt, (now() - t0)*200);
  double t1 = now(); int nl = 0; for (int r = 0; r < 2; r++) for (int k0 = 0; k0 < Kt; k0 += 6) for (int n = 0; n < 100; n++, nl++) s.step(k0, std::min(6, Kt - k0), 1, n > 0, 0, 0); cudaDeviceSynchronize(); printf("446 columns, batches of 6, 100 steps each: %.2f ms per step\n", (now() - t1)*1e3/200);
}
