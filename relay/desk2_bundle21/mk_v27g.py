"""python mk_v27g.py old.py new.py    E21 (desk 2): FD_FS_MERGED=1 = the coefficient tables of the interior stress kernel of the fine role in ONE array fs_tab[c, z, x];
planes with equal data are stored once. The 'other mechanism' tables are the own ones of the opposite y parity, so 36 K reads become 18 with FD_Q_CB2 (72 -> 36 with
4 mechanisms). FD_FS_MERGED=2: also the 1D z tables of FD_SO_Z=8 in one array. Only eq_s changes; same arithmetic. Unset = unchanged."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('eq_s = [Eq(FIELDS[s].forward, FIELDS[s] + stress_increment(s, rate_of)) for s in STRESS_LAW]\n', '''FS_MERGED = os.environ.get('FD_FS_MERGED', '0') if DG_ROLE == 'fine' else '0'   # v27g (desk 2, E21)
_eq_s = lambda: [Eq(FIELDS[s].forward, FIELDS[s] + stress_increment(s, rate_of)) for s in STRESS_LAW]
if FS_MERGED == '0':
    eq_s = _eq_s()
else:
    assert FS_MERGED in ('1', '2') and VAR == 'xz' and not ELASTIC and not FOLD and not OOC_LT and NPROCS == 1, "FD_FS_MERGED: 1 | 2; viscoelastic x-z medium, in-core, one process"
    _nm = list(dict.fromkeys(nm_ for l_ in STRESS_LAW.values() for nm_, _ in l_)); _pl, _ix, _at = [], {}, {}
    for f_ in [A_[nm_] for nm_ in _nm for A_ in (UF, MT)] + [KC[(nm_, r_, b_)] for nm_ in _nm for r_ in ROLE_XOR for b_ in (0, 1)]:
        k_ = np.asarray(f_.data).tobytes()
        if k_ not in _ix:
            _ix[k_] = len(_pl); _pl.append(np.array(f_.data))
        _at[f_.name] = _ix[k_]
    _tab = lambda n_, a_, d_: Function(name=n_, grid=grid, dimensions=d_, shape=(len(a_),) + tuple(grid.shape[grid.dimensions.index(q_)] for q_ in d_[1:]), space_order=0, dtype=np.float32)
    _d2 = tuple(d_ for d_ in grid.dimensions if d_ in (x, z)); _ct = Dimension(name='ct')
    FS_TABS = [_tab('fs_tab', _pl, (_ct,) + _d2)]; FS_TABS[0].data[:] = np.stack(_pl)
    _mat0, _ysel0 = mat, ysel; _pk = lambda F: FS_TABS[0][_at[F.name], x, z]        # x, z: any storage order (E4 translates)
    mat = lambda F: _pk(F) if F.name in _at else _mat0(F)
    ysel = lambda F: MY[0][y] * _pk(F[0]) + MY[1][y] * _pk(F[1]) if F[0].name in _at and F[1].name in _at else _ysel0(F)
    eq_s = _eq_s(); mat, ysel = _mat0, _ysel0
    if FS_MERGED == '2' and SYM8:
        _zf = [F_ for k_ in ('en', 'eh') for _, F_ in FS_TAB[k_]]; _zt = Dimension(name='czt'); FS_TABS.append(_tab('fs_ztab', [F_.data for F_ in _zf], (_zt, z)))
        FS_TABS[1].data[:] = np.stack([np.asarray(F_.data) for F_ in _zf]); eq_s = [Eq(e_.lhs, e_.rhs.xreplace({F_[z]: FS_TABS[1][j_, z] for j_, F_ in enumerate(_zf)})) for e_ in eq_s]
    rprint(f"FD_FS_MERGED={FS_MERGED}: {len(_nm) * 2 * (1 + len(ROLE_XOR))} coefficient tables of the stress kernel in {len(_pl)} planes of one array")
''')
open(sys.argv[2], 'w').write(s)
