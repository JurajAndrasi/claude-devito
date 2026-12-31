// E17 test 2: 2.5D route, many 2D (x, z) problems, one per k_y, in one launch.  nvcc -O3 -arch=sm_121 batch2d.cu -o batch2d; ./batch2d 889 52
// Real fields: vx vz sxx syy szz sxz ~ cos(ky y), vy sxy syz ~ sin(ky y); d/dy -> -+ kap (discrete symbol of the staggered stencil).
// Question: how many k_y fit into the L2, i.e. where does ns/pt jump from the L2 value to the DRAM value?  60 B/pt state, 889 x 52 = 2.8 MB per k_y.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#ifndef HOST_TEST
#include <cuda_runtime.h>
#endif
struct G { int X, Z, K; long s, p; float *f[15], *kap; };                      // [k][z][x]; f: vx vy vz | sxx syy szz sxy sxz syz | 6 psi
__device__ __forceinline__ float D8(float a1, float b1, float a2, float b2, float a3, float b3, float a4, float b4)
{ return 1.216774f*(a1 - b1) - 0.093006f*(a2 - b2) + 0.014743f*(a3 - b3) - 0.001645f*(a4 - b4); }
__device__ __forceinline__ float df(const float *f, long s) { return D8(f[s], f[0], f[2*s], f[-s], f[3*s], f[-2*s], f[4*s], f[-3*s]); }
__device__ __forceinline__ float db(const float *f, long s) { return D8(f[0], f[-s], f[s], f[-2*s], f[2*s], f[-3*s], f[3*s], f[-4*s]); }
#define POINT(g) long n = (long) blockIdx.x*blockDim.x + threadIdx.x; if (n >= (long) g.X*g.Z*g.K) return; \
  const int x = n % g.X, z = (n /= g.X) % g.Z, k = n / g.Z; const long i = k*g.p + (z + 4)*g.s + x + 4; const float q = g.kap[k]; \
  const bool soft = z < 10 && 2*x > g.X; auto f = [&](int c) { return g.f[c] + i; }
__global__ void vel(G g)
{
  POINT(g); const float b = soft ? 0.36f : 0.27f;
  *f(0) += b*(df(f(3), 1) + q**f(6) + db(f(7), g.s));
  *f(1) += b*(db(f(6), 1) - q**f(4) + db(f(8), g.s));
  *f(2) += b*(db(f(7), 1) + q**f(8) + df(f(5), g.s));
}
__global__ void sig(G g)
{
  POINT(g); const int m = (x + z) & 1;
  const float mu = soft ? 0.006f : 0.15f, la = soft ? 0.025f : 0.30f, a = m ? 0.98f : 0.90f, w = soft ? 0.02f : 0.004f;
  const float e[6] = {db(f(0), 1), q**f(1), db(f(2), g.s), df(f(1), 1) - q**f(0), df(f(0), g.s) + df(f(2), 1), df(f(1), g.s) - q**f(2)}, tr = la*(e[0] + e[1] + e[2]);
  for (int c = 0; c < 6; c++) { const float d = c < 3 ? tr + 2.0f*mu*e[c] : mu*e[c], r = a**f(9 + c) + w*d; *f(9 + c) = r; *f(3 + c) += d - r; }
}
int main(int c, char **v)
{
  G g; g.X = c > 1 ? atoi(v[1]) : 889; g.Z = c > 2 ? atoi(v[2]) : 52; g.s = (g.X + 8 + 31)/32*32; g.p = g.s*(g.Z + 8);
  for (int K : {1, 2, 4, 6, 8, 10, 12, 16, 24, 64, 256}) {
    g.K = K; const long N = g.p*K, P = (long) g.X*g.Z*K; const int n = 200 + 20000/K;
    float *a; cudaMalloc((void **) &a, (15*N + K)*4); float *u = (float *) calloc(15*N + K, 4);
    for (int k = 0; k < K; k++) { const float t = 0.9f*k/K; u[15*N + k] = 2*(1.216774f*sinf(t/2) - 0.093006f*sinf(1.5f*t) + 0.014743f*sinf(2.5f*t) - 0.001645f*sinf(3.5f*t)); }
    for (int k = 0; k < K; k++) for (int j = 0; j < 9; j++) u[j*N + k*g.p + (g.Z/2 + 4)*g.s + g.X/2 + j] = 1;
    cudaMemcpy(a, u, (15*N + K)*4, cudaMemcpyHostToDevice);
    for (int j = 0; j < 15; j++) g.f[j] = a + j*N;
    g.kap = a + 15*N; auto t0 = std::chrono::steady_clock::now(); const dim3 B((P + 127)/128);
    for (int it = -50; it < n; it++) { if (it == 0) { cudaDeviceSynchronize(); t0 = std::chrono::steady_clock::now(); } vel<<<B, 128>>>(g); sig<<<B, 128>>>(g); }
    cudaDeviceSynchronize(); const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/n;
    cudaMemcpy(u, a, 15*N*4, cudaMemcpyDeviceToHost); double m = 0; for (long i = 0; i < 3*N; i++) m = fmax(m, fabs(u[i]));
    printf("%4d k_y, %6.1f MB: %8.1f us/step, %.3f ns/pt (max |v| %.3g)\n", K, 60e-6*N, us, us*1e3/P, m); fflush(stdout);
    free(u); cudaFree(a);
  }
}
