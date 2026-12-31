# mk_v27wb3.py (desk 5, H19): FD_X_BLOCKS close to the surface and to the silt base. Run after mk_v27wb.py 0d273cda and mk_v27wbfix.py 34899ae1.
# python mk_v27wb3.py IN.py OUT.py     Acts only with FD_X_BLOCKS; unset = unchanged.
# 1. The wall blocks start at row 2: in rows 0 and 1 (surface rows) they fight the free-surface equations (vx error 16 % at 10 m).
# 2. The base blocks start next to the wall again (x0 + 0.6 h, as without wall blocks); the two sets share no row.
import sys
s = open(sys.argv[1]).read()
def r(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)
r("(2.6 if os.environ.get('FD_X_BLOCKS') else 0.6)", "0.6")
r("fgrid('wbl_mn', (z,), ((k_ >= 1) & (k_ <= kr)).astype(float))", "fgrid('wbl_mn', (z,), ((k_ >= 2) & (k_ <= kr)).astype(float))")
r("fgrid('wbl_mh', (z,), (k_ <= kr).astype(float))", "fgrid('wbl_mh', (z,), ((k_ >= 2) & (k_ <= kr)).astype(float))")
r("(column {ic}), rows 1..{kr};", "(column {ic}), rows 2..{kr};")
open(sys.argv[2], 'w').write(s)
