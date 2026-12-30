"""E11: kernel launches without host waits (async queue 1), optionally replayed as CUDA graphs. Needs custom_kernel.py next to it (+ rock_kernel.py for rock=).
Driver:  before step 0 (instead of patch_all / patch_rock):   import queue_kernel as qk; qk.patch(dict(SEQ), base={'Fv': 'fuse_surf2', 'Fs': 'fuse_surf2'}, rock=('Cv', 'Cs'))
         after the pinning loop:   qk.free_run(dict(SEQ), graph=False)        # until here every operator still waits at its end
         before EVERY acc_update_self / host read, and before t_loop is taken:   ACC.acc_wait_all()
Per-operator times (TC) then only show the host part. graph=True: sections without `time` (no source / receiver) are captured once per time parity."""
import ctypes, re
import numpy as np
from custom_kernel import MODES, patch_operator, need


def queue(src):
    P = re.search(r'extern "C" int \w+\((.*?)\);', src, re.S).group(1)
    key = [f'(*{v}).data' for v in re.findall(r'(\w+_vec)\b', P)] + [v for v in re.findall(r'const \w+ (\w+)', P) if v not in ('time_m', 'time_M')]
    src, n = re.subn(r'(#pragma acc parallel loop[^\n]*)', r'\1 async(1)', src)
    need(n > 0 and src.count('\n  for (int time = ') == 1 and '#pragma acc exit data' in src, 'one time loop with kernels expected')
    ns = 0

    def section(m):
        nonlocal ns
        ind, sec, body = m.groups()
        if re.search(r'\btime\b', body) or 'acc parallel' not in body:
            return m.group(0)
        g = f'fd_g[{ns}][time_m%2]'; ns += 1
        return (f'{ind}START({sec})\n{ind}if (fd_free == 2 && {g}) accx_graph_launch(&{g}, 1); else {{\n{ind}if (fd_free == 2) accx_async_begin_capture(1);{body}'
                f'{ind}if (fd_free == 2) {{ accx_async_end_capture(1, &{g}); fd_ncap++; accx_graph_launch(&{g}, 1); }} }}\n{ind}STOP({sec},timers)')
    src = re.sub(r'( *)START\((section\d+)\)(\n.*?)\1STOP\(\2,timers\)', section, src, flags=re.S)
    init = f'''  static acc_graph_t fd_g[{ns + 1}][2] = {{}}; static unsigned long fd_k0 = 0; unsigned long fd_k = 7;
  auto fd_h = [&fd_k](const void *p, size_t n) {{ for (size_t i = 0; i < n; i++) fd_k = fd_k*1099511628211UL ^ ((const unsigned char *) p)[i]; }};
  {' '.join(f'fd_h(&{v}, sizeof({v}));' for v in key)}
  if (fd_k != fd_k0) {{ fd_k0 = fd_k; for (auto &g : fd_g) g[0] = g[1] = acc_graph_t(); }}          /* other arguments: capture again */
'''
    i = src.index('\n  for (int time = ') + 1; src = src[:i] + init + src[i:]
    i = src.index('  #pragma acc exit data'); src = src[:i] + '  if (fd_free == 0)\n  {\n    #pragma acc wait(1)\n  }\n' + src[i:]
    i = src.index('extern "C" int ')
    return src[:i] + 'extern "C" { int fd_free = 0; int fd_ncap = 0; }      /* 0 wait at the end, 1 no wait, 2 no wait + graphs */\n' + src[i:], \
        f'{n} asynchronous launches, {ns} graph sections'


def patch(ops, base={}, rock=()):
    ok = {}
    for k, op in ops.items():
        f = MODES[base[k]] if k in base else (lambda s: (s, ''))
        if k in rock:
            from rock_kernel import rock as lit
            D = {p.name: np.asarray(p.data) for p in op.parameters if getattr(p, 'is_DiscreteFunction', False) and not p.is_SparseFunction and len(p.dimensions) < 3}
            f = lambda s, D=D: lit(s, D)

        def both(s, f=f):
            a, ia = f(s); b, ib = queue(a); return b, f'{ia}; {ib}'.strip('; ')
        ok[k] = patch_operator(op, both, 'queue_' + base.get(k, 'rock' if k in rock else 'gen'))
    return ok


def free_run(ops, graph=False):
    """call only after all arrays are pinned on the device (addresses are baked into the graphs)"""
    need(all('_queue_' in str(op._soname) for op in ops.values()), 'an operator was refused: a synchronous one would race with the others')
    for op in ops.values():
        ctypes.c_int.in_dll(op._lib, 'fd_free').value = 2 if graph else 1
captures = lambda ops: {k: ctypes.c_int.in_dll(o._lib, 'fd_ncap').value for k, o in ops.items() if '_queue_' in str(o._soname)}
