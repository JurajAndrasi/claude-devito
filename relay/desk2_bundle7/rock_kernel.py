"""E7: coefficient tables -> literals where the medium is homogeneous (dgrid coarse role = rock only). Needs custom_kernel.py (c7040967) next to it.
Driver, before step 0:   from rock_kernel import patch_rock; patch_rock({'Cv': Cn['op_v'], 'Cs': Cn['op_s']})
A 2D array [x][z] is replaced only if its data are exactly constant, or exactly 2-periodic in x and z (coarse-grained Q pattern); same arithmetic."""
import re
import numpy as np
from custom_kernel import patch_operator

BLEND = re.compile(r'my0\[y\]\*(\w+)\[x\]\[z\] \+ my1\[y\]\*(\w+)\[x\]\[z\]')
lit = lambda v: f'{float(v):.9e}F'                          # 10 digits: exact float32 round trip

def rock(src, D):
    """src: generated code; D: {array name: numpy data} -> (new code, note)"""
    per = {n: a[:2, :2] for n, a in D.items() if a.ndim == 2 and min(a.shape) > 3 and np.array_equal(a[2:], a[:-2]) and np.array_equal(a[:, 2:], a[:, :-2])}
    con = {n: lit(a[0, 0]) for n, a in per.items() if np.all(a == a[0, 0])}
    one = [n for n in ('qmx', 'qmy', 'qmz') if n in D and np.all(D[n] == 1.0)]
    par = 'my1' in D and np.all((D['my0'] == 1) ^ (D['my1'] == 1)) and np.all(D['my0'] + D['my1'] == 1)
    L, out, i, n_ref = src.split('\n'), [], 0, 0
    while i < len(L):
        if not re.match(r'\s*#pragma acc parallel loop collapse\(3\)', L[i]) or 'for (int x =' not in L[i + 1]:
            out.append(L[i]); i += 1
            continue
        a = i + 1
        while 'for (int z =' not in L[a]:
            a += 1
        a += 2                                               # first statement of the innermost body
        e = a
        while L[e].strip() != '}':
            e += 1
        T, body = {}, '\n'.join(L[a:e])

        def blend(m):                                        # (x parity, z parity, y parity) -> 8 values
            p, q = m.groups()
            if not par or p not in per or q not in per:
                return m.group(0)
            v = tuple(float((per[q] if k & 1 else per[p])[k >> 2, (k >> 1) & 1]) for k in range(8))
            return T.setdefault(v, f'kq{len(T)}')
        new = BLEND.sub(blend, body)
        new = re.sub(r'\b(\w+)\[x\]\[z\]', lambda m: con.get(m.group(1), m.group(0)), new)
        new = re.sub(r'\b(qm[xyz])\[\w+(?: \+ 1)?\]', lambda m: '1.0F' if m.group(1) in one else m.group(0), new)
        dec = []
        if T:
            col = [tuple(v[k] for v in T) for k in range(8)]
            cls = sorted(set(col))
            assert len(cls) <= 4, 'more than 4 mechanisms'
            c = [cls[min(j, len(cls) - 1)] for j in range(4)]
            dec = [f'          const int lq = (0x{sum(cls.index(col[k]) << 2*k for k in range(8)):x} >> 2*(((x & 1) << 2) | ((z & 1) << 1) | (my1[y] > 0.5F))) & 3;'] + \
                  [f'          const float {n} = lq & 2 ? (lq & 1 ? {lit(c[3][j])} : {lit(c[2][j])}) : (lq & 1 ? {lit(c[1][j])} : {lit(c[0][j])});' for j, n in enumerate(T.values())]
        new = '\n'.join(dec + [new])
        n_ref += len(re.findall(r'\]\[z\]', body)) - len(re.findall(r'\]\[z\]', new))
        out.append(re.sub(r'present\(([^)]*)\)', lambda m: 'present(' + ','.join(n for n in m.group(1).split(',') if re.search(rf'\b{n}\[', new)) + ')', L[i]))
        out += L[i + 1:a] + new.split('\n')
        i = e
    return '\n'.join(out), f'{len(con)} constant + {len(per) - len(con)} alternating arrays as literals, {n_ref} table reads removed' if n_ref else ''


def patch_rock(ops):
    for name, op in ops.items():
        D = {p.name: np.asarray(p.data) for p in op.parameters if getattr(p, 'is_DiscreteFunction', False) and not p.is_SparseFunction and len(p.dimensions) < 3}
        print(name, end=' ')
        patch_operator(op, lambda s: rock(s, D), 'rock')
