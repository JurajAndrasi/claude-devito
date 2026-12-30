"""python mk_fp16.py FULL_MPI_v27m.py FULL_MPI_v27m16.py      (E10; also applies to v27j)
FD_PSI_FP16=1 (fine dgrid role): the 6 coarse-grained psi are stored in 16 bit (IEEE half, random rounding), all arithmetic stays float32; -12 B/pt memory.
FD_PSI_EXP=<k>: scale 2^k instead of the automatic one. Unset = unchanged operators."""
import sys
s = open(sys.argv[1]).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)


rep("    PSI = {cp: Function(name=f'psi_{cp}', grid=grid, space_order=PSI_SO, dtype=np.float32, **LZ) for cp in ZCOMP}\n",
    """    PSI = {cp: Function(name=f'psi_{cp}', grid=grid, space_order=PSI_SO, dtype=np.uint16 if PSI16 else np.float32, **LZ) for cp in ZCOMP}
""")
rep("# ---------- Coarse-grained psi and coefficients ----------\n", '''# ---------- E10 (desk 2): psi in 16 bit ----------
PSI16 = os.environ.get('FD_PSI_FP16', '0') == '1' and DG_ROLE != 'coarse' and not ELASTIC
if PSI16:
    _bad = [n_ for n_, c_ in (('no fine dgrid role', DG_ROLE != 'fine'), ('out-of-core', bool(OOC_LT)), ('MPI', USE_MPI or NPROCS > 1), ('plane wave', PLANE_WAVE is not None),
            ('no source', not SOURCES)) if c_]
    assert not _bad, f"FD_PSI_FP16=1 is not possible with: {', '.join(_bad)}"
    # largest psi ~ strain rate one cell from the source ~ |dF/dt| / (mu h^2), |dM/dt| / (mu h^3) -> 2^k puts it near 2^12 (fp16: 6e-5 .. 6.5e4)
    _e0 = max(np.max(np.abs(np.diff(M_))) / dt / h**(2 if s_['type'] == 'force' else 3) for M_, s_ in zip(SRC_MN, SOURCES)) / float(np.min(U['mu_xz']))
    PSI_EXP = int(os.environ.get('FD_PSI_EXP') or np.floor(12 - np.log2(_e0)))
    FP16_H = os.path.join(os.path.abspath(OUT_ROOT), 'fd_fp16.h')
    with open(FP16_H, 'w') as _fh:
        _fh.write("""#pragma once
union fd_fu { float f; unsigned u; };
#pragma acc routine seq
static inline float fd_h2f(const unsigned short h)          /* 16 -> 32 bit; no denormal float32 used */
{ fd_fu o; o.u = (unsigned) (h & 0x7fff) << 13; if (o.u < (1u << 23)) { o.u += 113u << 23; o.f -= 6.103515625e-5F; } else o.u += 112u << 23; return h & 0x8000 ? -o.f : o.f; }
#pragma acc routine seq
static inline unsigned short fd_f2h(const float x, const int i, const int j, const int k, const int n)          /* random rounding (unbiased), clamped */
{ unsigned r = (unsigned) i*0x9E3779B1u ^ (unsigned) j*0x85EBCA77u ^ (unsigned) k*0xC2B2AE3Du ^ (unsigned) n*0x27D4EB2Fu;
  r ^= r >> 15; r *= 0x2C1B3C6Du; r ^= r >> 12; r *= 0x297A2D39u; r = (r ^ (r >> 15)) & 0x1fffu; fd_fu v; v.f = x < 0 ? -x : x; unsigned h;
  if (v.f < 6.103515625e-5F) h = (unsigned) (v.f*16777216.0F + (float) r*(1.0F/8192.0F)); else { h = (v.u - (112u << 23) + r) >> 13; if (h > 0x7bff) h = 0x7bff; }
  return (unsigned short) (h | (x < 0 ? 0x8000u : 0u)); }
""")
    from devito.symbolics import DefFunction as _DefF
    _DevOp = Operator
    def Operator(*a_, **k_):
        o_ = _DevOp(*a_, **k_); o_._includes.add(FP16_H); return o_
    rprint(f"FD_PSI_FP16: psi x 2^{PSI_EXP} in 16 bit (estimated peak psi {_e0:.2e} 1/s)")
class PsiRead:
    """psi[...] as float32"""
    def __init__(self, P): self.P = P
    def __getitem__(self, ind): return _DefF('fd_h2f', (self.P[ind],)) * 2.0**-PSI_EXP if PSI16 else self.P[ind]
psi_write = lambda e: _DefF('fd_f2h', (e * 2.0**PSI_EXP, x, y, z, grid.time_dim)) if PSI16 else e
def psi16_report():
    """after the run (host data current): largest stored psi / limit; 1 = clamped -> smaller FD_PSI_EXP"""
    print('FD_PSI_FP16: largest stored code / limit:', {c_: round(int((np.asarray(P_.data) & 0x7fff).max()) / 0x7bff, 3) for c_, P_ in PSI.items()}, flush=True)
# ---------- Coarse-grained psi and coefficients ----------
''')
rep("    P = PSI[cp]\n    QM_ = 1 if FOLD", "    P = PsiRead(PSI[cp])\n    QM_ = 1 if FOLD")
rep("    new = ysel(AW) * lhs + ysel(BW) * rate\n", "    old = PsiRead(P)[x, y, z]; new = ysel(AW) * old + ysel(BW) * rate\n")
rep("        return [Eq(lhs, m * new + (1 - m) * lhs)]\n    return [Eq(lhs.subs({z: k}), new.subs({z: k}))]\n",
    "        return [Eq(lhs, psi_write(m * new + (1 - m) * old))]\n    return [Eq(lhs.subs({z: k}), psi_write(new).subs({z: k}))]\n")
rep("    return [Eq(lhs, lhs + ysel(BW) * delta, subdomain=sd,", "    return [Eq(lhs, psi_write(PsiRead(PSI[cp])[x, y, z] + ysel(BW) * delta), subdomain=sd,")
open(sys.argv[2], 'w').write(s)
