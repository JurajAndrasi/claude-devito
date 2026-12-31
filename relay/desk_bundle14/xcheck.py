"""xcheck v2 (D14): two independent layer-mode codes against each other: modeslab.py / modes3d.py (desk 1) and modal_gx10.py (desk 4), same medium, displacement of unit surface forces, all 9 components.
python xcheck.py ky  [--law Q20]              single (f, k_y), 5 stations, about 2 min on 1 core
python xcheck.py sum [--law Q20] [--f 6,16]   after the k_y sum, rows 300 and 6000 m, about 5 min on 1 core
Error = largest |difference| over the 9 components / largest |value| of that receiver. Pass <= 0.3 %."""
import os, sys, argparse; os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, modes3d as A, modal_gx10 as B
from modeslab import grid, Side, green
p = argparse.ArgumentParser(); p.add_argument('mode'); p.add_argument('--law', default='Q20'); p.add_argument('--f', default='6,16'); a = p.parse_args(); X = np.array([-390., -200., -60., 60., 200., 380., 1000.]); J = [0, 1, 2]; bad = 0
def show(nm, u, v):
    global bad
    e = 100*abs(u - v).max((1, 2))/abs(v).max((1, 2)); bad += e.max() > .3; print(nm, 'error at x', X.astype(int).tolist(), np.round(e, 3).tolist(), '%', '' if e.max() <= .3 else '<-- above 0.3 %', flush=True)
if a.mode == 'ky':
    for f, kys in ((1., (.002, .01)), (3., (.005, .03)), (8., (.01, .05, .2)), (14., (.02, .08, .3)), (20., (.03, .12, .5))):
        eps = .1; w = 2*np.pi*f + 1j*eps; si, ro = A.medium(f, a.law); g = grid(f, p=8, ppe=.55, absl=3.); L = Side(g, lambda z: ro, w); R = Side(g, lambda z: si if z < 25 else ro, w); l, r = B.sides(f, a.law, eps, **B.ZG)
        for ky in kys:
            for xs in (-300., -100., 30., 100., 500.): show('%g Hz, k_y %g, station %5g m:' % (f, ky, xs), green([L, R], [0.], ky, xs, X), B.point(l, r, ky, xs, X, J))
else:
    for f in map(float, a.f.split(',')):
        for y, kw, T in ((300., dict(Ly=10e3, kmax=0.), 8.), (6000., dict(Ly=48e3, kmax=.28), 40.)):
            for xs in (-100., 100.):
                eps = 4.6/T; u = A.one((f, dict(eps=eps, law=a.law, absl=3., rows=[y], x=X, xs=xs, **kw)))[0][0]/(-1j*(2*np.pi*f + 1j*eps)); show('%g Hz, row y %g m, station %g m:' % (f, y, xs), u, B.spectrum(f, a.law, eps, xs, X, J, y=y)[0])
print('FAILED' if bad else 'OK')
