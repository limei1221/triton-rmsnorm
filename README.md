# Fused RMSNorm in Triton and CUDA C++

Fused RMSNorm forward and backward kernels written in Triton (`rms-norm.py`) and
CUDA C++ (kernels in `rms-norm.cu`, PyTorch bindings in `rms-norm.cpp`), with a
correctness check against PyTorch and forward and backward benchmarks. Both versions
use the same algorithm.

Throughput on an RTX 4090 with PyTorch 2.14.1, Triton 3.8.0, and CUDA 13.2, for `M = 4096`
rows in `float16`. Higher is better.

**Forward**

![RMSNorm forward benchmark](images/rms-norm-forward.png)

**Backward** (each measurement includes the forward and backward pass)

![RMSNorm backward benchmark](images/rms-norm-backward.png)

At small `N`, the Triton backward numbers are limited by the CPU time needed to
launch the kernels, not by the kernels themselves. The CUDA C++ version has less
launch overhead, so it is faster there. At large `N` the two perform about the same.

## Usage

Requires a CUDA GPU and a PyTorch version that has `F.rms_norm` (2.4+). Compiling the
CUDA C++ version also needs a C++ compiler and the CUDA toolkit (`nvcc`), with the
same major version as `torch.version.cuda`.

```bash
pip install torch triton matplotlib pandas ninja
python rms-norm.py
```

The first run takes about 20 seconds longer, to compile the CUDA C++ version. The script checks
the outputs and gradients against PyTorch, then benchmarks Triton, CUDA C++, Torch,
and TorchCompiled. Results are written to `images/` as `rms-norm-forward` and
`rms-norm-backward`, each as `.png` and `.csv`.

## Profiling

The benchmark shows which version is faster. To see why, `profile-rms-norm.py` runs
either the Triton or the CUDA C++ version for one value of `N`, with each forward and
backward pass in its own NVTX range, so that
[Nsight Systems](https://developer.nvidia.com/nsight-systems) can report on them
separately. It needs the `nsys` command.

Record a trace of each version:

```bash
N=1024
mkdir -p profiles
for version in triton cuda; do
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
        -o profiles/rmsnorm-$version-$N python profile-rms-norm.py $version $N
done
```

`--trace=cuda,nvtx` records the kernels, CUDA API calls, and ranges. `--sample=none` and
`--cpuctxsw=none` turn off CPU profiling, which isn't needed here and adds overhead.

Then print the reports:

```bash
for report in nvtx_kern_sum:base nvtx_pushpop_sum nvtx_gpu_proj_sum; do
    for version in triton cuda; do
        nsys stats --force-export=true --timeunit usec --report $report \
            profiles/rmsnorm-$version-$N.nsys-rep
    done
done
```

Compare the `triton` and `cuda` rows, and ignore the `warmup` ones:

| Report | Shows | Use it to compare |
|---|---|---|
| `nvtx_kern_sum` | GPU time of each kernel | the kernels themselves |
| `nvtx_pushpop_sum` | CPU time of each range | the cost of launching the kernels |
| `nvtx_gpu_proj_sum` | time from the start of the first kernel to the end of the last | the GPU time of a whole pass, including gaps between kernels |

If a pass takes much longer in `nvtx_gpu_proj_sum` than its kernels add up to in
`nvtx_kern_sum`, the GPU is waiting for the CPU to launch the next kernel.

To see the timelines, open the `.nsys-rep` files from `profiles/` in the Nsight Systems app.

### Results

Median times in µs over 100 passes, on the same machine as the benchmarks.

#### End-to-end time

This is the time from calling a pass until the GPU has finished it. The script prints it,
so run it without `nsys` to leave out the tracing overhead:

```bash
python profile-rms-norm.py triton 1024
```

| | Triton, `N = 1024` | CUDA C++, `N = 1024` | Triton, `N = 15872` | CUDA C++, `N = 15872` |
|---|---|---|---|---|
| Forward | 85 | 41 | 332 | 292 |
| Backward | 190 | 120 | 556 | 521 |
| Total | 275 | 161 | 888 | 812 |

The table shows how long a single pass takes. Each pass starts with an idle GPU,
so the measured time includes the wait for the CPU to launch the first kernel.

The throughput benchmark runs passes back to back. When `N` is large, the CPU
can queue the next pass while the GPU is still running the current one. That
leaves the GPU little or no time waiting between passes, so Triton and CUDA C++
achieve similar throughput even though Triton takes longer to launch each pass.

#### Breakdown

These times are from the `nsys` traces. Tracing slows down every launch, so the CPU times
and gaps are longer than in a normal run.

The CPU launches kernels without waiting for them to finish, so the CPU and GPU are
partly busy at the same time. That overlap counts only once in the total:

> total time = CPU time + kernel time − overlap

**Forward**

| | Triton, `N = 1024` | CUDA C++, `N = 1024` | Triton, `N = 15872` | CUDA C++, `N = 15872` |
|---|---|---|---|---|
| Kernel (GPU) | 6.4 | 6.2 | 267.1 | 266.4 |
| CPU time | 142.5 | 42.7 | 88.1 | 42.0 |
| Overlap | 6.4 | 6.2 | 13.7 | 10.2 |
| **Total time** | **142.5** | **42.7** | **341.7** | **298.2** |

**Backward**

| | Triton, `N = 1024` | CUDA C++, `N = 1024` | Triton, `N = 15872` | CUDA C++, `N = 15872` |
|---|---|---|---|---|
| Zeroing buffers | 2.0 | 2.0 | 3.1 | 3.1 |
| `dx` kernel | 23.8 | 29.2 | 432.7 | 441.8 |
| `dw` kernel | 5.4 | 18.0 | 2.8 | 5.7 |
| All kernels | 31.2 | 49.2 | 438.6 | 450.7 |
| Gaps between kernels | 162.6 | 35.6 | 81.3 | 34.1 |
| GPU time, including gaps | 194.1 | 84.8 | 520.2 | 485.1 |
| CPU time | 366.5 | 139.3 | 220.9 | 139.9 |
| Overlap | 31.2 | 42.8 | 73.3 | 44.9 |
| **Total time** | **366.5** | **145.9** | **587.3** | **546.6** |

Each row is a separate median, so the rows don't add up exactly. "Zeroing buffers" is
PyTorch clearing the locks and partial sums, shown as `vectorized_elementwise_kernel`
in the reports.

- **Overlap:** at `N = 1024`, all or nearly all of the GPU work finishes while the CPU is
  still busy, so the CPU time sets the total. At `N = 15872`, the CPU finishes early and
  the GPU runs on alone for most of the pass.
- **Forward:** the kernels take the same time in both versions. Triton needs more CPU
  time to launch its kernel.
- **Backward:** Triton's kernels are faster, mostly because of `dw` at `N = 1024` and
  `dx` at `N = 15872`. But the GPU waits longer between them, so the whole pass takes
  longer on the GPU.
- **CPU time** is about the same for both values of `N` with CUDA C++. With Triton it
  varies a lot from pass to pass, for example from 220 to 440 µs for backward at
  `N = 1024`.

#### Timelines

A few passes at `N = 1024` in Nsight Systems, starting with the last warmup pass. The
`Kernel` row shows when the GPU is busy. The `NVTX` row under `CUDA HW` shows the GPU time
of each pass, including gaps, and the one under `python` shows the CPU time. The two
screenshots use different time scales, so compare the times on the ranges, not their widths.

**Triton**

![Triton timeline at N = 1024](images/rms-norm-timeline-triton-1024.png)

**CUDA C++**

![CUDA C++ timeline at N = 1024](images/rms-norm-timeline-cuda-1024.png)

In both versions the GPU is idle most of the time, waiting for the CPU to launch the next
kernel. The waits are longer with Triton.

## Math

Everything below is for a single row $\mathbf{x} \in \mathbb{R}^{N}$. Rows are
independent, except that they share $\mathbf{w}$, so its gradient is summed over
all rows.

### Forward pass

First compute the scalar $r = 1 / \text{RMS}(\mathbf{x})$, then normalize and scale:

```math
r = \left( \frac{1}{N} \sum_{i=1}^{N} x_i^2 + \epsilon \right)^{-1/2},
\qquad
\hat{\mathbf{x}} = r\, \mathbf{x},
\qquad
\mathbf{y} = \hat{\mathbf{x}} \odot \mathbf{w}
```

The forward kernels save $r$ for the backward pass.

### Backward pass

Given the upstream gradient $\mathbf{dy} = \partial L / \partial \mathbf{y}$, the
kernels compute:

```math
\begin{aligned}
\mathbf{dw} &= \mathbf{dy} \odot \hat{\mathbf{x}} \\
\partial L / \partial \hat{\mathbf{x}} &= \mathbf{dy} \odot \mathbf{w} := \mathbf{g} \\
\mathbf{dx} &= r\, \mathbf{g} - \frac{r^3}{N} (\mathbf{g} \cdot \mathbf{x})\, \mathbf{x}
\end{aligned}
```

Both $\mathbf{dw}$ and
$\mathbf{g}$ follow directly from $\mathbf{y} = \hat{\mathbf{x}} \odot \mathbf{w}$.

#### Deriving dx

Each $x_j$ affects the loss in two ways: directly through $\hat{x}_j = r x_j$, and
through $r$, which scales every element of $\hat{\mathbf{x}}$.

**Step 1: apply the chain rule.** Changing $x_j$ can change every $\hat{x}_i$, so sum
over all of them:

```math
\frac{\partial L}{\partial x_j}
= \sum_{i=1}^{N} g_i\, \frac{\partial \hat{x}_i}{\partial x_j}
```

Since $\hat{x}_i = r\, x_i$ and both factors can depend on $x_j$, use the product rule:

```math
\frac{\partial \hat{x}_i}{\partial x_j}
= r\, \frac{\partial x_i}{\partial x_j} + x_i\, \frac{\partial r}{\partial x_j}
```

Here $\partial x_i / \partial x_j$ is 1 if $i = j$ and 0 otherwise, so only $r\, g_j$
survives from the first term. In the second, $\partial r / \partial x_j$ does not
depend on $i$, so it comes out of the sum and leaves
$\sum_i g_i x_i = \mathbf{g} \cdot \mathbf{x}$:

```math
\frac{\partial L}{\partial x_j}
= \underbrace{r\, g_j}_{\text{direct}}
+ \underbrace{(\mathbf{g} \cdot \mathbf{x})\, \frac{\partial r}{\partial x_j}}_{\text{through } r}
```

**Step 2: differentiate r.** Write $r = s^{-1/2}$ with $s = \frac{1}{N} \sum_i x_i^2 + \epsilon$:

```math
\frac{\partial r}{\partial x_j}
= -\frac{1}{2} s^{-3/2} \cdot \frac{2 x_j}{N}
= -\frac{r^3}{N}\, x_j
```

**Step 3: substitute.**

```math
\frac{\partial L}{\partial x_j} = r\, g_j - \frac{r^3}{N} (\mathbf{g} \cdot \mathbf{x})\, x_j
```

In vector form, this is the $\mathbf{dx}$ formula above.
