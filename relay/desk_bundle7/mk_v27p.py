"""python mk_v27p.py old.py new.py    D6 (desk 1): CPML damping target from the environment, both DG roles.
FD_RPML=<R0>: all sides; FD_RPML_Z=<R0>: bottom only. Unset = unchanged."""
import sys
s = open(sys.argv[1]).read()
a = "np.log(1.0 / R_pml) / (2.0 * L_SIDE[k])"
assert s.count(a) == 1, s.count(a)
s = s.replace(a, "np.log(1.0 / _rpml(k)) / (2.0 * L_SIDE[k])")
a = "D_MAX  = {k: ((PML_POWER + 1.0)"
assert s.count(a) == 1, s.count(a)
s = s.replace(a, """def _rpml(k):
    \"\"\"v27p: target reflection of side k\"\"\"
    r_ = os.environ.get('FD_RPML_Z') if k == 'z_hi' else None
    return float(r_ or os.environ.get('FD_RPML') or R_pml)
if os.environ.get('FD_RPML') or os.environ.get('FD_RPML_Z'):
    rprint('FD_RPML (v27p): CPML target reflection', {k: _rpml(k) for k in PML_W})
""" + a)
open(sys.argv[2], 'w').write(s)
