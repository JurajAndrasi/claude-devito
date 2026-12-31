"""mk_dgrid_kc.py (desk 3, F15): python mk_dgrid_kc.py IN.py OUT.py      IN = bench/dgrid_run.py 49d0541c or any later version (sbp3, yw, mr ...); apply it last.
FD_DG_KCOARSE=<K> (3; odd): coarse rows more than FD_DG_KJ=<J> (4) rows below z_I take one step K dt per K fine steps (symplectic split, desk 3 F2). The coarse role is built a second time with K dt; its operators run on
the fields of the first one below row J + 4 (v) / J + 6 (stress); the ordinary operators run every step on the rows above, with the bottom CPML off. Three small operators hand the stresses of the rows in between over as one
impulse per K steps. The entries 'Cv' and 'Cs' of CALLS are wrapped, so the time loop, the exchange, the monitor and the y window stay as they are. Unset = same operators and calls."""
import re, sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
rep("def build(role, extra):\n", "KC, KJ, KC_X = int(os.environ.get('FD_DG_KCOARSE', '1')), int(os.environ.get('FD_DG_KJ', '4')), {}   # F15: read before build() clears FD_DG_*\ndef build(role, extra):\n    KC_X[role] = dict(extra)\n")
m = [q for q in re.finditer(r"^for a_, n_(, _)? in PIN\.values\(\):\n    ACC\.acc_copyin\(a_, n_\)\n", s, re.M)]; assert len(m) == 1, len(m)
s = s[:m[0].start()] + r'''if KC > 1:                                                          # F15: multirate coarse step
    import re
    assert KC % 2 == 1 and not globals().get('LTSK') and not globals().get('OOC'), 'FD_DG_KCOARSE: odd, not with LTS'
    Cn2 = build('coarse', {**KC_X['coarse'], 'FD_DG_DT': KC * dt})
    assert np.isclose(Cn2['dt'], KC * dt) and tuple(Cn2['shape']) == tuple(sc), (Cn2['dt'], Cn2['shape'])
    KC_ST = {f_.name for o_ in ('op_v', 'op_s') for f_ in Cn[o_].writes}                       # state arrays (v, stresses, all psi): always those of the first build
    def kc_args(o, kw):
        """argument list as for CALLS, names, and the arrays on the device"""
        A = o.arguments(**{**kw, 'time_m': 1, 'time_M': 1}); PN = [p.name for p in o.parameters]; at = o.cfunction.argtypes or [None] * len(PN); V = []
        for k, ty in zip(PN, at):
            v = A[k]; V.append(ty(v.item() if hasattr(v, 'item') else v) if ty is not None and isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) else v)
        for p in o.parameters:
            if getattr(p, 'is_DiscreteFunction', False) and p.name not in KC_ST:
                b_ = p._data_allocated; ACC.acc_copyin(b_.ctypes.data, b_.nbytes)
        return V, PN
    def kc_pair(i_, o, o2, r):
        """calls for the rows 0 .. r - 1 (every step) and r .. bottom (K dt) of the coarse operator in CALLS[i_]"""
        c = CALLS[i_]; V, PN = c[2], [p.name for p in o.parameters]; V2, PN2 = kc_args(o2, {**kw_for(o2, Cn2), 'dt': KC * dt}); assert PN == PN2, 'the two coarse builds differ'
        U = lambda v, n: type(v)(n) if isinstance(v, ctypes._SimpleCData) else n
        zt = [k for k, n_ in enumerate(PN) if re.match(r'z_rtkn', n_)]; Z = list(V); Z[PN.index('z_M')] = U(V[PN.index('z_M')], r - 1)
        for k in zt: Z[k] = U(V[k], 0)
        S = [V[k] if n_ in KC_ST or n_ in ('time_m', 'time_M') or re.match(r'y_', n_) else V2[k] for k, n_ in enumerate(PN)]; S[PN.index('z_m')] = U(V[PN.index('z_m')], r)   # time and y arguments are shared objects
        print(f"[dgrid] F15 {c[0]}: rows 0-{r - 1} every step, {r}-{V[PN.index('z_M')]} every {KC}; bottom slab arguments {[PN[k] for k in zt]}", flush=True)
        return lambda: c[1](*Z), lambda: o2.cfunction(*S), V[c[3]]
    kc_i = {c[0]: k for k, c in enumerate(CALLS)}; CEQ_ = Cn.get('XC_EQ', Eq); J_ = KJ + 3          # main-code rows: node J + 3 / half row J + 2 = first slow stress row
    kc_ix = lambda f, l, r: f[tuple({cx: cx, cy: cy, cz: r}.get(d, l) for d in f.dimensions)]
    kc_rows = [(n_, r) for n_, R_ in (('sxx', [J_]), ('syy', [J_]), ('sxy', [J_]), ('szz', [J_, J_ + 1, J_ + 2]), ('sxz', [J_ - 1, J_, J_ + 1]), ('syz', [J_ - 1, J_, J_ + 1])) for r in R_]
    kc_b = {q_: Function(name=f'kc_{q_[0]}{q_[1]}', shape=(ncx, ncy), dimensions=(cx, cy)) for q_ in kc_rows}
    kc_on = lambda a: [e for q_ in kc_rows for e in (CEQ_(kc_b[q_][cx, cy], kc_ix(CF[q_[0]], ct, q_[1])), CEQ_(kc_ix(CF[q_[0]], ct, q_[1]), a * kc_b[q_][cx, cy]))]
    kc_op = dict(on=Operator(kc_on(float(KC)), name='KCa'), off=Operator(kc_on(0.0), name='KCb'), back=Operator([CEQ_(kc_ix(CF[q_[0]], ct, q_[1]), kc_b[q_][cx, cy]) for q_ in kc_rows], name='KCc'),
                 copy=Operator([CEQ_(kc_ix(CF[n_], ct, r), kc_ix(CF[n_], ct + 1, r)) for n_ in ('vx', 'vy', 'vz') for r in range(J_ + 1, J_ + 5)], name='KCd'))
    KC_C = {}
    for k_, o_ in kc_op.items():
        V_, PN_ = kc_args(o_, dict(devicerm=0) if any(p.name == 'devicerm' for p in o_.parameters) else {}); KC_C[k_] = (o_.cfunction, V_, PN_.index('time_m'), PN_.index('time_M'))
    def kc_x(k_, n):
        f_, V_, a_, b_ = KC_C[k_]
        for i_ in (a_, b_): V_[i_] = type(V_[i_])(n) if isinstance(V_[i_], ctypes._SimpleCData) else ctypes.c_int(n)
        f_(*V_)
    kc_v, kc_s, KC_N = kc_pair(kc_i['Cv'], Cn['op_v'], Cn2['op_v'], J_ + 1), kc_pair(kc_i['Cs'], Cn['op_s'], Cn2['op_s'], J_ + 3), [None, 0]
    def kc_cv(*_):
        n = int(getattr(kc_v[2], 'value', kc_v[2])); KC_N[1] = 0 if KC_N[0] is None or n != KC_N[0] + 1 else (KC_N[1] + 1) % KC; KC_N[0] = n
        if KC_N[1] == 0: kc_v[1](); kc_x('copy', n)
        kc_x('on' if KC_N[1] == 0 else 'off', n); kc_v[0](); kc_x('back', n)
    def kc_cs(*_):
        if KC_N[1] == 0: kc_s[1]()
        kc_s[0]()
    for n_, f_ in (('Cv', kc_cv), ('Cs', kc_cs)): c_ = CALLS[kc_i[n_]]; CALLS[kc_i[n_]] = type(c_)((c_[0], f_) + tuple(c_[2:]))
''' + s[m[0].start():]
open(sys.argv[2], 'w').write(s)
