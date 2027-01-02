"""python mk_v27xlo.py old.py new.py    E25 (desk 2), after mk_v27p.py (b3a837a0): FD_RPML_XLO=<R0> = CPML damping target of the side x_lo only, both DG roles. Unset = unchanged.
Reason: at the 6 km row waves meet x_lo (-510 m, 410 m from station x -100) at 4-9 degrees, where R0 1e-6 still reflects. Only rock touches x_lo; the growth seen with FD_RPML=1e-12 on all sides
needs silt in the strip (desk 3, F7). Not tested for stability: 60 s noise first."""
import sys
s = open(sys.argv[1]).read()
a = "r_ = os.environ.get('FD_RPML_Z') if k == 'z_hi' else None\n"
assert s.count(a) == 1, 'run mk_v27p.py first'
s = s.replace(a, "r_ = os.environ.get('FD_RPML_Z') if k == 'z_hi' else os.environ.get('FD_RPML_XLO') if k == 'x_lo' else None      # v27xlo (desk 2, E25)\n")
a = "if os.environ.get('FD_RPML') or os.environ.get('FD_RPML_Z'):\n"
assert s.count(a) == 1, s.count(a)
s = s.replace(a, "if any(os.environ.get(q_) for q_ in ('FD_RPML', 'FD_RPML_Z', 'FD_RPML_XLO')):\n")
open(sys.argv[2], 'w').write(s)
