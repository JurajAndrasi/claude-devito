"""mk_ck_xmarch.py - custom_kernel.py b70a9204 (ck_v3) -> 79cba75b: adds mode 'xmarch' (GX10 chat, 12-30).

    python mk_ck_xmarch.py custom_kernel.py          # in place; the old file is kept as custom_kernel_b70a9204.py

Use: FD_CUSTOM_KERNEL=xmarch [FD_XMARCH_CHUNK=8] [FD_CUSTOM_KERNEL_COARSE=1] with bench/dgrid_run.py (hook since 87dd134b).
Bitwise by construction (loop order only). Turing / discrete GPUs; GB10 showed no gain in 12-22/23 tests."""
import hashlib, shutil, sys

p = sys.argv[1]
s = open(p).read()
h = hashlib.md5(s.encode()).hexdigest()
assert h.startswith('b70a9204'), f'{p}: md5 {h}, expected b70a9204 (custom_kernel c7040967 + ck_v3.patch)'
shutil.copy(p, p.replace('.py', '_b70a9204.py'))
add = r'''

# ---------------------------------------------------------------- rewrite 'xmarch' (HP 12-22/23: Turing -12...-14 %, GB10 no gain)
def xmarch(src):
    """every collapse(3) kernel over x = x_m..x_M, then y, then z: x split in chunks of FD_XMARCH_CHUNK (default 8), the chunk's x points
    run sequentially inside one thread (x outer chunk index, y, z collapsed; then x inner). Each point is computed by the same statement
    as before, so bitwise. Index order [x][y][z] only."""
    ch = int(os.environ.get('FD_XMARCH_CHUNK', '8'))
    need(ch >= 2, f'FD_XMARCH_CHUNK={ch}')
    L, n, i = src.split('\n'), 0, 0
    while i < len(L):
        l = L[i]
        if (l.strip().startswith('#pragma acc parallel loop collapse(3)') and i + 6 < len(L)
                and re.fullmatch(r'\s*for \(int x = x_m; x <= x_M; x \+= 1\)', L[i + 1]) and L[i + 2].strip() == '{'
                and re.match(r'\s*for \(int y = ', L[i + 3]) and L[i + 4].strip() == '{'
                and re.match(r'\s*for \(int z = ', L[i + 5]) and L[i + 6].strip() == '{'):
            ind = L[i + 1][:len(L[i + 1]) - len(L[i + 1].lstrip())]
            zi = L[i + 6][:len(L[i + 6]) - len(L[i + 6].lstrip())] + '  '
            depth, zc = 0, None
            for j in range(i + 6, len(L)):
                depth += L[j].count('{') - L[j].count('}')
                if depth == 0:
                    zc = j
                    break
            need(zc is not None, 'unbalanced braces')
            body = L[i + 7:zc]
            need(not any(re.search(r'\bx\b\s*(\+\+|\+=|-=|=[^=])', b) for b in body), 'kernel body writes x')
            L[i + 1] = f'{ind}for (int xb = 0; xb <= (x_M - x_m) / {ch}; xb += 1)'
            new = ([L[i + 6], f'{zi}#pragma acc loop seq', f'{zi}for (int x = x_m + xb*{ch}; x <= x_M && x < x_m + (xb + 1)*{ch}; x += 1)', f'{zi}{{']
                   + ['  ' + b for b in body] + [f'{zi}}}'])
            L[i + 6:zc] = new
            n += 1
            i = i + 6 + len(new)
            continue
        i += 1
    need(n > 0, 'no collapse(3) kernel over x = x_m..x_M, y, z')
    nest = re.findall(r'collapse\(3\).*\n *for \(int ([xyz]|xb) .*\n *\{\n *for \(int ([xyz]) .*\n *\{\n *for \(int ([xyz]) ', '\n'.join(L))
    need(all(a in ('x', 'xb') for a, _, _ in nest), 'index order is not [x][y][z] (x-contiguous layout?): x-march not applicable')
    return '\n'.join(L), f'x-march chunk {ch} on {n} kernels'
'''
anchor = "\nMODES = {m: layout(f) for m, f in MODES.items()}\n"
assert s.count(anchor) == 1
s = s.replace(anchor, anchor + add + "\nMODES['xmarch'] = xmarch                                            # not through layout(): [x][y][z] only\n")
s = s.replace("  identity      same source through the hook = control.\n",
              "  identity      same source through the hook = control.\n  xmarch        x-march loop order (Turing-class discrete GPUs, HP 2060 -12...-14 %; GB10 no gain): x in chunks of FD_XMARCH_CHUNK\n                (default 8) run sequentially per thread. Bitwise. Not combined with the fuse modes; [x][y][z] layout only.\n")
open(p, 'w').write(s)
h = hashlib.md5(open(p, 'rb').read()).hexdigest()
assert h.startswith('79cba75b'), f'result md5 {h}, expected 79cba75b'
print(p, h)
