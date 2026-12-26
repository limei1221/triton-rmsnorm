"""Run the Triton and CUDA C++ versions under NVTX ranges, for Nsight Systems.

See the Profiling section in README.md for how to use it.
"""
import importlib.util
import sys
from pathlib import Path

import torch

# rms-norm.py has a hyphen in its name, so it can't be imported with an import statement
spec = importlib.util.spec_from_file_location('rms_norm', Path(__file__).with_name('rms-norm.py'))
rms = importlib.util.module_from_spec(spec)
sys.modules['rms_norm'] = rms
spec.loader.exec_module(rms)

M, STEPS, WARMUP_STEPS = 4096, 100, 10


def step(name, fn, x, weight, dy, eps=1e-5):
    x.grad, weight.grad = None, None
    # Synchronize between ranges, so that each one starts with an idle GPU and its CPU
    # time is the launch cost, not time spent waiting for earlier kernels
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range(f'{name} forward'):
        y = fn(x, weight, eps)
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range(f'{name} backward'):
        y.backward(dy)
    torch.cuda.synchronize()


def main(N, dtype=torch.float16, device='cuda'):
    # Run backward on this thread. NVTX ranges are per thread, so the backward kernels
    # would otherwise not be matched to their range.
    torch.autograd.set_multithreading_enabled(False)

    weight = torch.rand(N, dtype=dtype, device=device, requires_grad=True)
    x = -2.3 + 0.5 * torch.randn((M, N), dtype=dtype, device=device)
    dy = .1 * torch.randn_like(x)
    x.requires_grad_(True)

    for name, fn in [('triton', rms.rms_norm), ('cuda', rms.rms_norm_cuda)]:
        # Triton compiles its kernels on the first call
        for _ in range(WARMUP_STEPS):
            step(f'warmup {name}', fn, x, weight, dy)
        for _ in range(STEPS):
            step(name, fn, x, weight, dy)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(f'usage: python {sys.argv[0]} N')
    main(int(sys.argv[1]))
