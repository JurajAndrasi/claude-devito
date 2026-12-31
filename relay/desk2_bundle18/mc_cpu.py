"""E18 CPU test: python mc_cpu.py [n=260] [nz=200] [procs=20] [seconds=20]     (numpy + scipy only; run on an idle CPU)
Rates of the four parts of the mode-coupling route with one LAPACK thread per process: eig (layer modes, once per frequency and side),
build (matching matrix from precomputed overlaps), solve (complex LU + 126 right-hand sides, complex128 and complex64), synth (modes -> 721 x, 3 components)."""
import os, sys
for v in ('OMP', 'OPENBLAS', 'MKL', 'NVPL', 'BLIS'): os.environ[f'{v}_NUM_THREADS'] = '1'
import time, multiprocessing as mp
import numpy as np, scipy.linalg as sl
n, nz, P, S = [int(a) for a in sys.argv[1:]] + [260, 200, 20, 20][len(sys.argv) - 1:]


def work(q):
    name, seed = q; r = np.random.default_rng(seed); c = lambda *s: (r.standard_normal(s) + 1j*r.standard_normal(s))/np.sqrt(2*s[-1])
    m = n//2; O = [c(n, m) for _ in range(8)]; A = c(n, n)*0.7 + np.diag(np.exp(1j*r.uniform(0, 6, n))); B = c(n, 126); X = np.arange(721)*2.5
    if name == 'eig':                                         # P-SV layer modes as a 2 nz problem linear in kappa^2 (nz nodes)
        E = c(2*nz, 2*nz)
        f = lambda: sl.eig(E, left=True, check_finite=False)
    elif name == 'build':                                     # two sides, 4 overlap integrals each, factors of (kx, ky) per mode
        f = lambda: np.hstack([sum(O[4*s + k]*np.sqrt(1.0 + k*np.arange(m) + 0.1j)[None, :] for k in range(4)) for s in (0, 1)])
    elif name == 'synth':                                     # exp(i kx x) for all modes and x, then (3 x 721) x modes x 126
        kx = r.uniform(0, 0.6, m) + 0.01j; U = [c(3, m) for _ in range(1)][0]; a = c(m, 126).astype(np.complex64)
        f = lambda: (np.exp(1j*kx[None, :]*X[:, None]).astype(np.complex64)[None]*U[:, None, :].astype(np.complex64)).reshape(-1, m) @ a
    else:
        dt = np.complex128 if name == 'solve128' else np.complex64; A1, B1 = A.astype(dt), B.astype(dt)
        f = lambda: sl.lu_solve(sl.lu_factor(A1, check_finite=False), B1, check_finite=False)
    f(); t = time.perf_counter(); k = 0
    while time.perf_counter() - t < S: f(); k += 1
    return k/(time.perf_counter() - t)


if __name__ == '__main__':
    T = {}
    with mp.Pool(P) as p:
        for name in ('eig', 'build', 'solve128', 'solve64', 'synth'):
            T[name] = sum(p.map(work, [(name, i) for i in range(P)], chunksize=1))
            print(f'{name:9s} {T[name]:10.1f} per s with {P} processes', flush=True)
    NF, NS = 120*19.7, 300*120*(20**2 - 0.3**2)/2              # frequencies (T 120 s), systems: 300 f values of ky per frequency
    print(f'{NF:.0f} frequencies, {NS:.3g} systems: eig {2*NF/T["eig"]/60:.1f} min, build {NS/T["build"]/60:.1f}, solve128 {NS/T["solve128"]/60:.1f}, '
          f'solve64 {NS/T["solve64"]/60:.1f}, synth {NS/T["synth"]/60:.1f} min (42 stations x 3 forces)')
