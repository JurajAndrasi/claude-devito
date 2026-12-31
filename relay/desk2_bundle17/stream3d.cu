// E17 test 1: is the fused psi + stress kernel limited by L2 -> SM loads?  nvcc -O3 -arch=sm_121 stream3d.cu -o stream3d; ./stream3d 889 2653 28 100
// N = naive (one thread per point, all stencil points from global memory); S = streaming in y: x-z plane in shared memory, y window in registers.
// SO8 in x, y, z; one mechanism per point ((x + y + z) mod 2), two materials as literals; [y][z][x]; synthetic v (not updated); no neighbour rule for psi.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#ifndef HOST_TEST
#include <cuda_runtime.h>
#endif
struct G { int X, Y, Z; long s, p; float *v[3], *S[6], *P[6]; };            // s = row z, p = plane y
constexpr int TX = 32, TZ = 28, CH = 64, W = TX + 8, NT = TX*TZ;
__device__ __forceinline__ float D8(float a1, float b1, float a2, float b2, float a3, float b3, float a4, float b4)
{ return 1.216774f*(a1 - b1) - 0.093006f*(a2 - b2) + 0.014743f*(a3 - b3) - 0.001645f*(a4 - b4); }
template <class A> __device__ __forceinline__ float df(A f) { return D8(f(1), f(0), f(2), f(-1), f(3), f(-2), f(4), f(-3)); }   // forward half point
template <class A> __device__ __forceinline__ float db(A f) { return D8(f(0), f(-1), f(1), f(-2), f(2), f(-3), f(3), f(-4)); }   // backward half point
__device__ __forceinline__ void upd(const G &g, long i, int x, int y, int z, const float *e)
{
  const bool soft = z < 10 && 2*x > g.X; const int m = (x + y + z) & 1;
  const float mu = soft ? 0.076f : 2.5f, la = soft ? 0.32f : 5.0f, a = m ? 0.98f : 0.90f, q = soft ? 0.02f : 0.004f, tr = la*(e[0] + e[1] + e[2]);
  for (int c = 0; c < 6; c++) {
    const float d = c < 3 ? tr + 2.0f*mu*e[c] : mu*e[c], r = a*g.P[c][i] + q*d; g.P[c][i] = r; g.S[c][i] += 1e-3f*(d - r); }
}
__global__ void naive(G g, long i0)
{
  long k = i0 + (long) blockIdx.x*blockDim.x + threadIdx.x; if (k >= (long) g.X*g.Y*g.Z) return;
  const int x = k % g.X, z = (k /= g.X) % g.Z, y = k / g.Z; const long i = (y + 4)*g.p + (z + 4)*g.s + x + 4;
  auto V = [&](int c, long s) { const float *f = g.v[c] + i; return [=](int m) { return f[m*s]; }; };
  const float e[6] = {db(V(0, 1)), db(V(1, g.p)), db(V(2, g.s)), df(V(0, g.p)) + df(V(1, 1)), df(V(0, g.s)) + df(V(2, 1)), df(V(1, g.s)) + df(V(2, g.p))};
  upd(g, i, x, y, z, e);
}
__global__ void stream(G g)                                                    // block = 32 x 28 threads (x, z), marches CH planes in y
{
  __shared__ float s[3][TZ + 8][W];
  const int t = threadIdx.x, tx = t % TX, z = t / TX, x = blockIdx.x*TX + tx, y0 = blockIdx.y*CH; const bool on = x < g.X && z < g.Z;
  const long c0 = 4*g.s + 4, i0 = c0 + z*g.s + x; float w[3][8];                // vx, vz: y - 3 .. y + 4; vy: y - 4 .. y + 3
  if (on) for (int c = 0; c < 3; c++) for (int m = 1; m < 8; m++) w[c][m] = g.v[c][(y0 + m - (c == 1))*g.p + i0];
  for (int y = y0; y < y0 + CH && y < g.Y; y++) {
    const long py = (y + 4)*g.p;
    if (on) for (int c = 0; c < 3; c++) { for (int m = 0; m < 7; m++) w[c][m] = w[c][m + 1]; w[c][7] = g.v[c][py + (c == 1 ? 3 : 4)*g.p + i0]; }
    for (int k = t; k < W*(TZ + 8); k += NT) { const int a = k % W, b = k / W; const int xx = blockIdx.x*TX + a;
      if (xx < g.X + 8 && b < g.Z + 8) for (int c = 0; c < 3; c++) s[c][b][a] = g.v[c][py + b*g.s + xx]; }
    __syncthreads();
    if (on) {
      auto V = [&](int c, int d) { const float *f = &s[c][z + 4][tx + 4]; return [=](int m) { return f[m*d]; }; };
      auto Y = [&](int c) { const float *f = w[c] + (c == 1 ? 4 : 3); return [=](int m) { return f[m]; }; };
      const float e[6] = {db(V(0, 1)), db(Y(1)), db(V(2, W)), df(Y(0)) + df(V(1, 1)), df(V(0, W)) + df(V(2, 1)), df(V(1, W)) + df(Y(2))};
      upd(g, py + i0, x, y, z, e);
    }
    __syncthreads();
  }
}
int main(int c, char **v)
{
  G g; g.X = c > 1 ? atoi(v[1]) : 445; g.Y = c > 2 ? atoi(v[2]) : 445; g.Z = c > 3 ? atoi(v[3]) : 28; const int n = c > 4 ? atoi(v[4]) : 100;
  if (g.Z > TZ) return printf("nz <= %d\n", TZ), 1;
  g.s = (g.X + 8 + 31)/32*32; g.p = g.s*(g.Z + 8); const long N = g.p*(g.Y + 8), P = (long) g.X*g.Y*g.Z; float *h[2]; double ms[2];
  for (int k = 0; k < 2; k++) {                                                // 0 = naive, 1 = streaming; same start values
    float *a; cudaMalloc((void **) &a, 15*N*4); h[k] = (float *) malloc(12*N*4); float *u = (float *) calloc(15*N, 4);
    for (long i = 0; i < 3*N; i++) u[i] = sinf(1e-3f*(i % 7919)) + 1e-3f*(i % 13);
    cudaMemcpy(a, u, 15*N*4, cudaMemcpyHostToDevice); free(u);
    for (int j = 0; j < 3; j++) g.v[j] = a + j*N; for (int j = 0; j < 6; j++) g.S[j] = a + (3 + j)*N, g.P[j] = a + (9 + j)*N;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = -5; it < n; it++) { if (it == 0) { cudaDeviceSynchronize(); t0 = std::chrono::steady_clock::now(); }
      if (k) stream<<<dim3((g.X + TX - 1)/TX, (g.Y + CH - 1)/CH), NT>>>(g); else naive<<<dim3((P + 127)/128), 128>>>(g, 0); }
    cudaDeviceSynchronize(); ms[k] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()/n;
    cudaMemcpy(h[k], a + 3*N, 12*N*4, cudaMemcpyDeviceToHost); cudaFree(a);
  }
  double d = 0, m = 0; for (long i = 0; i < 12*N; i++) { d = fmax(d, fabs(h[0][i] - h[1][i])); m = fmax(m, fabs(h[0][i])); }
  printf("%d x %d x %d: naive %.3f ns/pt, streaming %.3f ns/pt (108 B/pt = %.3f at 250 GB/s), max rel diff %.1e\n", g.X, g.Y, g.Z, ms[0]*1e6/P, ms[1]*1e6/P, 108/250., d/m);
}
