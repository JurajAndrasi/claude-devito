"""python mk_ch.py fs_bench_c8.cpp fs_bench_e6.cpp   (after mk_c8.py)   E6 part 2: variant C with 16 bit storage, fp32 arithmetic.
H = psi fp16   J = psi bf16, random rounding   K = H + coefficients KM, MM fp16.  PSC, KSC: scales for the fp16 range (synthetic amplitudes)."""
import re, sys; s = open(sys.argv[1]).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)


X = s[s.index('/* ---------------- layout x ---------------- */'):s.index('#ifndef W1')]
new = '''#define PSC 1.0e5F
#define KSC 1.0e-5F
#define SEQ _Pragma("acc routine seq") static inline
union FU { float f; unsigned u; };
SEQ float h2f(const unsigned short h) { FU o; o.u = (unsigned) (h & 0x7fff) << 13;
  if (o.u < (1u << 23)) { o.u += 113u << 23; o.f -= 6.103515625e-5F; } else o.u += 112u << 23; return h & 0x8000 ? -o.f : o.f; }
SEQ unsigned short f2h(const float x) { FU v; v.f = x < 0 ? -x : x; unsigned h;
  if (v.f < 6.103515625e-5F) h = (unsigned) (v.f*16777216.0F + 0.5F); else { h = (v.u - (112u << 23) + 0x1000u) >> 13; if (h > 0x7bff) h = 0x7bff; }
  return (unsigned short) (h | (x < 0 ? 0x8000u : 0u)); }
SEQ float RDJ(const unsigned short h) { FU o; o.u = (unsigned) h << 16; return o.f; }
SEQ unsigned short WRJ(const float x, const int i, const int it) { unsigned h = (unsigned) i*0x9E3779B1u ^ (unsigned) it*0x85EBCA77u;
  h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15; FU v; v.f = x; return (unsigned short) ((v.u + (h & 0xffffu)) >> 16); }
#define RDH(q) (h2f(q)*(1.0F/PSC))
#define WRH(x,i,it) f2h((x)*PSC)
#define NBL(R,o) const float s0 = 2.50F*R(PSI[o + i]), sx = 0.5F*(wxm[x]*R(PSI[o + i-PX]) + wxp[x]*R(PSI[o + i+PX])), sy = 0.5F*(wym[y]*R(PSI[o + i-PY]) + wyp[y]*R(PSI[o + i+PY])), sz = 0.5F*(wzm[z+1]*R(PSI[o + i-PZ]) + wzp[z+1]*R(PSI[o + i+PZ]));
#define KCL(j) (h2f(KM[(j)*2*N2 + kb])*(1.0F/KSC))
#define MML(j) (h2f(MM[(j)*N2 + m])*(1.0F/KSC))
#define MDL(j) (MML(9+(j)) + (MML(j) - MML(9+(j)))*qm)
#define ANL(j) (KCL(4*(j))*s0 + KCL(4*(j)+1)*sx + KCL(4*(j)+2)*sy + KCL(4*(j)+3)*sz)
'''
for f, v in (('psi', 'H'), ('sig', 'H'), ('psi', 'J'), ('sig', 'J'), ('sig', 'K')):
    i, r = X.index(f'static void b_{f}_x('), 'J' if v == 'J' else 'H'
    t = X[i:X.index('\n}\n', i) + 3].replace(f'b_{f}_x(', f'b_{f}_{v}(const int it, ', 1).replace('pxx,pyy,pzz,pxy,pxz,pyz', 'PSI')
    t, n = re.subn(r'  (?:const )?float \*__restrict pxx = [^;]*;', '  const int NP = m1x*m1y*m1z; unsigned short *__restrict PSI = G.PSI;', t)
    assert n == 1
    for k, p in enumerate(('pxx', 'pyy', 'pzz', 'pxy', 'pxz', 'pyz')):
        t = re.sub(rf'    {p}\[i\] = ([AB]\d)\*{p}\[i\] \+ (.*);', rf'    PSI[{k}*NP + i] = WR{r}(\1*RD{r}(PSI[{k}*NP + i]) + \2, {k}*NP + i, it);', t)
        t = t.replace(f'NB({p})', f'NBL(RD{r}, {k}*NP)')
        assert not re.search(rf'\b{p}\b', t), p
    if v == 'K':
        t, n = re.subn(r'const float \*__restrict KM = G.KM, \*__restrict MM = G.MM,', 'const unsigned short *__restrict KM = G.KH, *__restrict MM = G.MH; const float', t.replace('AN(', 'ANL(').replace('MD(', 'MDL('))
        assert n == 1
    new += t + '\n'
new += '''static void unpack(const char v) { float *f[6] = {G.psi_xx, G.psi_yy, G.psi_zz, G.psi_xy, G.psi_xz, G.psi_yz}; const unsigned short *PSI = G.PSI; const int NP = M1X*M1Y*M1Z, bf = v == 'J';
  for (int k = 0; k < 6; k++) { float *p = f[k];
    #pragma acc parallel loop present(p,PSI)
    for (int i = 0; i < NP; i++) p[i] = bf ? RDJ(PSI[k*NP + i]) : RDH(PSI[k*NP + i]); } }
'''
S = '/* ---------------- setup ---------------- */'
rep(S, new + S)
rep('  float *KM, *MM, *AB;', '  float *KM, *MM, *AB; unsigned short *PSI, *KH, *MH;')
rep('  to_dev();\n}', '''  if (l == 'x') { G.PSI = (unsigned short *) mk(3*n1 + 1); G.KH = (unsigned short *) mk(36*n2 + 1); G.MH = (unsigned short *) mk(9*n2 + 1);
    for (size_t i = 0; i < 72*n2; i++) G.KH[i] = f2h(G.KM[i]*KSC); for (size_t i = 0; i < 18*n2; i++) G.MH[i] = f2h(G.MM[i]*KSC); }
  to_dev();\n}''')
rep("if (v == '8') c8_psi", "if (v == 'H' || v == 'K') b_psi_H(it, o1, 0, NY, 1); else if (v == 'J') b_psi_J(it, o1, 0, NY, 1); else if (v == '8') c8_psi")
rep("if (v == '8') c8_sig", ''.join(f"if (v == '{q}') b_sig_{q}(it, o0, o1, 0, NY, 1); else " for q in 'HJK') + "if (v == '8') c8_sig")
rep("  const bool first = ref.empty();", "  if (strchr(\"HJK\", v)) unpack(v);\n  const bool first = ref.empty();")
open(sys.argv[2], 'w').write(s)
