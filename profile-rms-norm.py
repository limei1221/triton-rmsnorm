"""Run the Triton or CUDA C++ version under NVTX ranges, for Nsight Systems.

See the Profiling section in README.md for how to use it.
"""
import importlib.util
import sys
import time
from pathlib import Path
from statistics import median

import torch

# rms-norm.py has a hyphen in its name, so it can't be imported with an import statement
spec = importlib.util.spec_from_file_location('rms_norm', Path(__file__).with_name('rms-norm.py'))
rms = importlib.util.module_from_spec(spec)
sys.modules['rms_norm'] = rms
spec.loader.exec_module(rms)

M, STEPS, WARMUP_STEPS = 4096, 100, 10
VERSIONS = {'triton': rms.rms_norm, 'cuda': rms.rms_norm_cuda}


def timed(range_name, fn):
    """Run fn in an NVTX range. Return its result and the time in µs until the GPU is done."""
    # Start with an idle GPU, so that the CPU time of the range is the launch cost, not
    # time spent waiting for earlier kernels
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.cuda.nvtx.range(range_name):
        result = fn()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1e6


def step(name, fn, x, weight, dy, eps=1e-5):
    x.grad, weight.grad = None, None
    y, forward_us = timed(f'{name} forward', lambda: fn(x, weight, eps))
    _, backward_us = timed(f'{name} backward', lambda: y.backward(dy))
    return forward_us, backward_us, forward_us + backward_us


def main(name, N, dtype=torch.float16, device='cuda'):
    # Run backward on this thread. NVTX ranges are per thread, so the backward kernels
    # would otherwise not be matched to their range.
    torch.autograd.set_multithreading_enabled(False)

    weight = torch.rand(N, dtype=dtype, device=device, requires_grad=True)
    x = -2.3 + 0.5 * torch.randn((M, N), dtype=dtype, device=device)
    dy = .1 * torch.randn_like(x)
    x.requires_grad_(True)

    fn = VERSIONS[name]
    # Triton compiles its kernels on the first call
    for _ in range(WARMUP_STEPS):
        step(f'warmup {name}', fn, x, weight, dy)
    times = [step(name, fn, x, weight, dy) for _ in range(STEPS)]
    print(f'{name} N={N}: median end-to-end time in µs')
    for label, values in zip(['forward', 'backward', 'total'], zip(*times)):
        print(f'  {label:<8} {median(values):7.1f}')


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in VERSIONS:
        sys.exit(f'usage: python {sys.argv[0]} {{{",".join(VERSIONS)}}} N')
    main(sys.argv[1], int(sys.argv[2]))
