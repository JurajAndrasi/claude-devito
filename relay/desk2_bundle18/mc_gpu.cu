// E18 GPU test: nvcc -O3 -arch=sm_121 mc_gpu.cu -o mc_gpu -lcublas && ./mc_gpu 260 126      (n unknowns, right-hand sides)
// Batched complex LU of the matching systems in fp32 and fp64, one step of iterative refinement (residual in fp64), and the mode -> receiver product.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuComplex.h>
typedef cuFloatComplex C; typedef cuDoubleComplex Z;
template <class T> T *dev(size_t n) { T *p; if (cudaMalloc((void **) &p, n*sizeof(T))) { printf("no memory\n"); exit(1); } return p; }
__global__ void fill(Z *A, C *a, Z *B, C *b, long nA, long nB, int n)          // synthetic: unit diagonal + random part of spectral radius 0.5
{
  const long i = blockIdx.x*(long) blockDim.x + threadIdx.x; unsigned long long s = i*0x9E3779B97F4A7C15ull + 1; s ^= s >> 31; s *= 0xBF58476D1CE4E5B9ull; s ^= s >> 29;
  const double u = (s & 0xffffffff)/4294967296.0 - 0.5, v = (s >> 32)/4294967296.0 - 0.5, w = 1.2/sqrt((double) n);
  if (i < nA) { const long k = i % ((long) n*n); A[i] = make_cuDoubleComplex(u*w + (k % (n + 1) == 0), v*w); a[i] = make_cuFloatComplex(A[i].x, A[i].y); }
  if (i < nB) { B[i] = make_cuDoubleComplex(v, u); b[i] = make_cuFloatComplex(v, u); }
}
__global__ void conv(C *b, const Z *B, long N, Z *X, const C *x, int add)      // add: X += x, else b = (float) B
{ const long i = blockIdx.x*(long) blockDim.x + threadIdx.x; if (i >= N) return;
  if (add) X[i] = make_cuDoubleComplex((add > 1 ? X[i].x : 0) + x[i].x, (add > 1 ? X[i].y : 0) + x[i].y); else b[i] = make_cuFloatComplex(B[i].x, B[i].y); }
int main(int c, char **v)
{
  const int n = c > 1 ? atoi(v[1]) : 260, m = c > 2 ? atoi(v[2]) : 126, nr = 3*721, M = n/2; const double NS = 7.2e6; cublasHandle_t h; cublasCreate(&h);
  auto now = [] { cudaDeviceSynchronize(); return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  for (int nb : {256, 1024, 4096}) {
    const long nA = (long) nb*n*n, nB = (long) nb*n*m, N = nA > nB ? nA : nB; int info;
    Z *A = dev<Z>(nA), *A0 = dev<Z>(nA), *B = dev<Z>(nB), *R = dev<Z>(nB), *X = dev<Z>(nB); C *a = dev<C>(nA), *b = dev<C>(nB); int *ip = dev<int>((long) nb*n), *in = dev<int>(nb);
    std::vector<void *> p(5*nb); void **d = dev<void *>(5*nb);
    for (int i = 0; i < nb; i++) { p[i] = a + (long) i*n*n; p[nb + i] = b + (long) i*n*m; p[2*nb + i] = A + (long) i*n*n; p[3*nb + i] = R + (long) i*n*m; }
    cudaMemcpy(d, p.data(), 5*nb*sizeof(void *), cudaMemcpyHostToDevice); const dim3 G((N + 255)/256), H((nB + 255)/256);
    double t[6] = {0}; const Z one = make_cuDoubleComplex(1, 0), mone = make_cuDoubleComplex(-1, 0), zero = make_cuDoubleComplex(0, 0); double r0 = 0, r1 = 0, bn = 0;
    for (int it = 0; it < 2; it++) {                                            // the second pass counts
      fill<<<G, 256>>>(A0, a, B, b, nA, nB, n); cudaMemcpy(A, A0, nA*sizeof(Z), cudaMemcpyDeviceToDevice); cudaMemcpy(R, B, nB*sizeof(Z), cudaMemcpyDeviceToDevice);
      double q = now(), s; cublasCgetrfBatched(h, n, (C **) d, n, ip, in, nb); s = now(); t[0] = s - q; q = s;
      cublasCgetrsBatched(h, CUBLAS_OP_N, n, m, (C *const *) d, n, ip, (C *const *) (d + nb), n, &info, nb); s = now(); t[1] = s - q;
      cublasDznrm2(h, (int) (nB < 2000000000 ? nB : 2000000000), B, 1, &bn); q = now();
      for (int k = 1; k < 3; k++) {                                             // X = x; R = B - A X; correct once; residual again
        conv<<<H, 256>>>(b, R, nB, X, b, k); cudaMemcpy(R, B, nB*sizeof(Z), cudaMemcpyDeviceToDevice);
        cublasZgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, n, &mone, A0, n, (long) n*n, X, n, (long) n*m, &one, R, n, (long) n*m, nb);
        if (k == 1) { cublasDznrm2(h, nB, R, 1, &r0); conv<<<H, 256>>>(b, R, nB, X, b, 0); cublasCgetrsBatched(h, CUBLAS_OP_N, n, m, (C *const *) d, n, ip, (C *const *) (d + nb), n, &info, nb); }
        else cublasDznrm2(h, nB, R, 1, &r1);
      }
      s = now(); t[2] = s - q; cudaMemcpy(R, B, nB*sizeof(Z), cudaMemcpyDeviceToDevice); q = now();
      cublasZgetrfBatched(h, n, (Z **) (d + 2*nb), n, ip, in, nb); cublasZgetrsBatched(h, CUBLAS_OP_N, n, m, (Z *const *) (d + 2*nb), n, ip, (Z *const *) (d + 3*nb), n, &info, nb); t[3] = now() - q;
    }
    for (void *q : {(void *) A, (void *) A0, (void *) B, (void *) R, (void *) X, (void *) a}) cudaFree(q);
    const int ns = nb < 256 ? nb : 256; const C o1 = make_cuFloatComplex(1, 0), o0 = make_cuFloatComplex(0, 0); C *E = dev<C>((long) ns*nr*M), *u = dev<C>((long) nr*m*ns);
    cudaMemset(E, 0, (long) ns*nr*M*sizeof(C)); double q = 0;                   // receivers (3 x 721) x modes x right-hand sides
    for (int it = 0; it < 2; it++) { q = now(); cublasCgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, nr, m, M, &o1, E, nr, (long) nr*M, b, n, (long) n*m, &o0, u, nr, (long) nr*m, ns); t[4] = now() - q; }
    printf("n %d, %d rhs, batch %4d, us per system: fp32 LU %.1f, solve %.1f, refinement %.1f | fp64 LU + solve %.1f | receivers %.1f || residual fp32 %.1e, refined %.1e\n",
           n, m, nb, t[0]/nb*1e6, t[1]/nb*1e6, t[2]/nb*1e6, t[3]/nb*1e6, t[4]/ns*1e6, r0/bn, r1/bn);
    printf("   7.2e6 systems: fp32 + refinement %.1f min, fp64 %.1f min, receivers %.1f min\n", (t[0] + t[1] + t[2])/nb*NS/60, t[3]/nb*NS/60, t[4]/ns*NS/60); fflush(stdout);
    for (void *z : {(void *) b, (void *) ip, (void *) in, (void *) d, (void *) E, (void *) u}) cudaFree(z);
  }
}
