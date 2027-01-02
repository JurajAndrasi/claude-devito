# mk_v27chk.py (desk 5, 1.1.): names every FD_* variable that is set but not known to this file, e.g. FD_RPML_Z without mk_v27p.py. Only a line in the log (fine and coarse), no change of the run.
# FD_STRICT=1: stop instead. The list of known names is taken from the file here, so run this builder LAST.   python mk_v27chk.py IN.py OUT.py
# Variables of the driver are listed too; name them in FD_KNOWN=<name or start>,... (FD_BENCH and FD_DG are always accepted).
import sys, re
s = open(sys.argv[1]).read(); k = sorted(set(re.findall(r"['\"](FD_[A-Z0-9_]+)['\"]", s))); a = "D_MAX  = {k: ((PML_POWER + 1.0)"
assert s.count(a) == 1, s.count(a)
s = s.replace(a, "_known = " + repr(' '.join(k)) + """.split() + ['FD_STRICT', 'FD_KNOWN']   # v27chk
_unk = sorted(q_ for q_ in os.environ if q_.startswith('FD_') and q_ not in _known and not q_.startswith(('FD_BENCH', 'FD_DG') + tuple(w_ for w_ in os.environ.get('FD_KNOWN', '').split(',') if w_)))
if _unk: rprint('WARNING (v27chk): set, but not read by this file:', ', '.join(_unk))
assert not (_unk and os.environ.get('FD_STRICT') == '1'), f"FD_STRICT=1: unknown variables {_unk}"
""" + a)
open(sys.argv[2], 'w').write(s)
