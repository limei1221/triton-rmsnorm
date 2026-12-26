# Fused RMSNorm in Triton and CUDA C++

Fused RMSNorm forward and backward kernels written in Triton (`rms-norm.py`) and
CUDA C++ (kernels in `rms-norm.cu`, PyTorch bindings in `rms-norm.cpp`), with a
correctness check against PyTorch and forward and backward benchmarks. Both versions
use the same algorithm.

Throughput on an RTX 4090 with PyTorch 2.14.1, Triton 3.8.0, and CUDA 13.2, for `M = 4096`
rows in `float16`. Higher is better.

**Forward**

![RMSNorm forward benchmark](rms-norm-forward.png)

**Backward** (each measurement includes the forward and backward pass)

![RMSNorm backward benchmark](rms-norm-backward.png)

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
and TorchCompiled. Results are written to the current directory as
`rms-norm-forward` and `rms-norm-backward`, each as `.png` and `.csv`.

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
