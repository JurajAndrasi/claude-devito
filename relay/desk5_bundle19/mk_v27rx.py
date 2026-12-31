# mk_v27rx.py (desk 5, H19): FD_FS_RX=4 = desk 1's four-row surface weights (rx4.json) for vx / vy surface forces and receivers.
# python mk_v27rx.py IN.py OUT.py     IN: FULL_MPI_v27stage1yb.py or anything built on it. Needs FD_FS=sym8. Unset = unchanged.
import sys
s = open(sys.argv[1]).read()
def r(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)
r("[1.17403151092, -0.1740484178151, 0.2787154122141]\n", """[1.17403151092, -0.1740484178151, 0.2787154122141]
if os.environ.get('FD_FS_RX'):                               # v27rx: rows 0-3, then the slope weight (desk 1, rx4.json)
    assert os.environ['FD_FS_RX'] == '4' and os.environ.get('FD_FS') == 'sym8', "FD_FS_RX: only 4, with FD_FS=sym8"
    FS_RX = [1.234288, -0.300585, 0.093101, -0.026804, 0.255322]
    rprint(f"FD_FS_RX=4: vx / vy surface weights {FS_RX[:-1]}, slope {FS_RX[-1]}")
""")
r("'vx': tuple(enumerate(FS_RX[:2])), 'vy': tuple(enumerate(FS_RX[:2]))}", "'vx': tuple(enumerate(FS_RX[:-1])), 'vy': tuple(enumerate(FS_RX[:-1]))}")
r("((0, FS_RX[2] / 0.375),) if SYM8", "((0, FS_RX[-1] / 0.375),) if SYM8")
r("QUAD_W, SLOPE_C = np.array(FS_RX[:2]), FS_RX[2] * h", "QUAD_W, SLOPE_C = np.array(FS_RX[:-1]), FS_RX[-1] * h")
r("out.append((np.array([F_KMIN[comp], F_KMIN[comp] + 1]), QUAD_W.copy()))", "out.append((F_KMIN[comp] + np.arange(len(QUAD_W)), QUAD_W.copy()))")
open(sys.argv[2], 'w').write(s)
