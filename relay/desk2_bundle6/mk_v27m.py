"""python mk_v27m.py FULL_MPI_v27j.py FULL_MPI_v27m.py     (v27j md5 b0c7e43e)   E4: FD_FINE_XCONTIG=1 -> fine dgrid role stored as [y][z][x].
Unset: same Grid, same generated code. Set: Devito dimension order (y, z, x); f[t, x, y, z] and f.data keep the (x, y, z) order for all code."""
import sys
s = open(sys.argv[1]).read()


def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a)
    s = s.replace(a, b)
rep('# FULL_MPI_v27j.py = v27i + FD_DG_ZST', '# FULL_MPI_v27m.py = v27j + FD_FINE_XCONTIG=1 (fine dgrid role: x contiguous; unset = v27j)\n# FULL_MPI_v27j.py = v27i + FD_DG_ZST')
rep('x, y, z = grid.dimensions\n', '''x, y, z = grid.dimensions
XC = os.environ.get('FD_FINE_XCONTIG', '0') == '1' and DG_ROLE != 'coarse'      # v27m (E4): memory order [y][z][x]
if XC:
    _bad = [n_ for n_, c_ in (('no dgrid role (fine role only)', DG_ROLE != 'fine'), ('out-of-core', bool(OOC_LT)), ('MPI', USE_MPI or NPROCS > 1),
            ('FD_GPU_RESIDENT', RESIDENT), ('FD_SINGLE_BUF', os.environ.get('FD_SINGLE_BUF') == '1'),
            ('FD_MAT_INDIRECT', os.environ.get('FD_MAT_INDIRECT', '0') == '1')) if c_]
    assert not _bad, f"FD_FINE_XCONTIG=1 is not possible with: {', '.join(_bad)}"
    grid = Grid(shape=(n_y, n_z, n_x), extent=(extent[1], extent[2], extent[0]), origin=(origin[1], origin[2], origin[0]),
                dimensions=(y, z, x), dtype=np.float32)
    from devito.types.basic import AbstractFunction as _AF
    from devito.types.dense import DiscreteFunction as _DFn
    if not hasattr(_AF, '_xc_get'):                          # once per process; acts only on Functions that store x after z
        _AF._xc_get, _DFn._xc_data = _AF.__getitem__, _DFn.data
        def _xc_axes(f):
            """storage axis of every (time,) x, y, z axis, or None (normal order)"""
            n = [getattr(d, 'root', d).name for d in f.dimensions]
            if not ('x' in n and 'z' in n and n.index('x') > n.index('z')):
                return None
            return [i for i, c in enumerate(n) if c not in 'xyz'] + [n.index(c) for c in 'xyz' if c in n]
        def _xc_getitem(self, ind):
            ax = _xc_axes(self)
            if ax is None:
                return self._xc_get(ind)
            return self._xc_get(tuple(i for _, i in sorted(zip(ax, ind), key=lambda p: p[0])))
        _AF.__getitem__ = _xc_getitem
        _DFn.data = property(lambda f: f._xc_data if _xc_axes(f) is None else np.asarray(f._xc_data).transpose(_xc_axes(f)))
    rprint("FD_FINE_XCONTIG: memory order [y][z][x], x contiguous")
def XC_EQ(lhs, rhs, **kw):
    """Eq for the dgrid driver: a fine field [y][z][x] and an [x][y] plane in one equation need an explicit loop order."""
    from devito.ir.equations.algorithms import IgnoreDimSort as _IDS
    return Eq(lhs, rhs, **(dict(kw, implicit_dims=_IDS((grid.time_dim, y, x))) if XC else kw))
SP_AX = [1, 2, 0] if XC else [0, 1, 2]                       # grid order of the columns of gridpoints / interpolation_coeffs
''')
rep("if i == self.ax else d)", "if d.name == 'xyz'[self.ax] else d)", 2)
rep("    f = Function(name=name, grid=grid, dimensions=dims, shape=tuple(grid.shape[grid.dimensions.index(d)] for d in dims),",
    "    ds_ = tuple(d for d in grid.dimensions if d in dims) if XC else dims\n"
    "    f = Function(name=name, grid=grid, dimensions=ds_, shape=tuple(grid.shape[grid.dimensions.index(d)] for d in ds_),")
rep('    assert arr.shape == f.shape_global, f"{name}: global array {arr.shape} != {f.shape_global}"',
    '    assert arr.shape == (f.data.shape if XC else f.shape_global), f"{name}: global array {arr.shape} != {f.shape_global}"')
rep("A_ = _MPE_ARR[nm_]; ws_ = F_.shape[ax_]", "A_ = _MPE_ARR[nm_]; ws_ = F_.data.shape[ax_]")
rep("DIST.decomposition[ax] if len(a)] for ax in (0, 1)}", "DIST.decomposition[grid.dimensions.index((x, y)[ax])] if len(a)] for ax in (0, 1)}")
rep("                                       gridpoints=gp, interpolation_coeffs=ic, dtype=np.float32)",
    "                                       gridpoints=gp[:, SP_AX], interpolation_coeffs=ic[:, SP_AX], dtype=np.float32)")
rep("gridpoints=np.array(gps, dtype=np.int32)", "gridpoints=np.array(gps, dtype=np.int32)[:, SP_AX]", 2)
rep("interpolation_coeffs=np.array(ics)", "interpolation_coeffs=np.array(ics)[:, SP_AX]", 2)
open(sys.argv[2], 'w').write(s)
