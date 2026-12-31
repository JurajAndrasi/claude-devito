#!/usr/bin/env python3
"""modal2ref.py - far reference (row y 6000 m) for desk 1's gate3d.py from a finished `modal_gx10.py run` (desk 4, G20). numpy only.
  python modal_gx10.py run REF6 --law Q20 --xs -100 --force z --fmax 26 --T 40 --nproc 16 --tmax 36000      (restartable, same line)
  python modal2ref.py REF6 ref6_x-100_fz.npz [--every 8]                                                     (every 8th receiver = 20 m)
  python gate3d.py ref6_x-100_fz.npz JOBDIR --force z --fp <peak frequency of the FD source>
gate3d.py reads f, eps, T, x, rows, xs and V[f, row, x, component, force] = velocity spectrum per unit force history, transform exp(+i w t), w = 2 pi f + i eps.
modal_gx10 stores displacement U[x, component, force] in the same convention, so V = -i w U. Forces that were not computed stay NaN."""
import sys, json, argparse, os
import numpy as np
p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('out'); p.add_argument('--every', type=int, default=8); a = p.parse_args()
q = json.load(open(a.run + '/par.json')); ids = np.arange(q['i0'], q['i1'] + 1); miss = [i for i in ids if not os.path.exists(f"{a.run}/{i:05d}.npy")]
assert not miss, f'{len(miss)} frequencies missing: repeat the run line'; assert q['fmax'] >= 26, 'gate3d.py uses 5-26 Hz: run with --fmax 26'
keep = ids >= 4*q['T']; ids = ids[keep]; f = ids/q['T']; w = 2*np.pi*f + 1j*q['eps']; x = (np.arange(721)*2.5 - 400.)[::a.every]
V = np.full((len(ids), 1, len(x), 3, 3), np.nan + 0j, np.complex64)
for k, i in enumerate(ids):
    U = np.load(f'{a.run}/{i:05d}.npy')[::a.every].astype(complex)
    for m, c in enumerate(q['force']): V[k, 0, :, :, 'xyz'.index(c)] = -1j*w[k]*U[:, :, m]
np.savez(a.out, f=f, eps=q['eps'], T=q['T'], x=x, rows=np.array([6000.]), xs=q['xs'], law=q['law'], V=V); print(f'{len(f)} frequencies {f[0]:g}-{f[-1]:g} Hz, {len(x)} receivers -> {a.out}')
