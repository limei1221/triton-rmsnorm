// PyTorch side of the CUDA C++ version: checks the inputs, allocates the outputs, and
// exposes forward and backward to Python. The kernels are in rms-norm.cu.
// rms-norm.py compiles both files on first use with torch.utils.cpp_extension.load.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>

#include <tuple>

// Defined in rms-norm.cu
void launch_forward(c10::ScalarType dtype, const void* x, void* y, const void* w, float* rrms, int64_t M, int64_t N,
                    float eps, cudaStream_t stream);
void launch_backward(c10::ScalarType dtype, void* dx, void* dw, void* partial_dw, const void* dy, const void* x,
                     const void* w, const float* rrms, int* locks, int64_t M, int64_t N, int64_t group_size,
                     cudaStream_t stream);

namespace {

void check_input(const at::Tensor& t, const at::Tensor& x, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == x.device(), name, " must be on the same CUDA device as x");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// Returns y and the 1/rms of each row, which the backward pass needs
std::tuple<at::Tensor, at::Tensor> forward(const at::Tensor& x, const at::Tensor& w, double eps) {
  TORCH_CHECK(x.dim() >= 1 && x.numel() > 0, "x must not be empty");
  const int64_t N = x.size(-1), M = x.numel() / N;
  check_input(x, x, "x");
  check_input(w, x, "weight");
  TORCH_CHECK(w.dim() == 1 && w.size(0) == N && w.dtype() == x.dtype(), "weight must match x");

  const c10::cuda::CUDAGuard guard(x.device());
  at::Tensor y = at::empty_like(x);
  at::Tensor rrms = at::empty({M}, x.options().dtype(at::kFloat));
  launch_forward(x.scalar_type(), x.const_data_ptr(), y.mutable_data_ptr(), w.const_data_ptr(),
                 rrms.mutable_data_ptr<float>(), M, N, eps, c10::cuda::getCurrentCUDAStream());
  return {y, rrms};
}

// Returns dx and dw
std::tuple<at::Tensor, at::Tensor> backward(const at::Tensor& dy, const at::Tensor& x, const at::Tensor& w,
                                            const at::Tensor& rrms) {
  const int64_t N = x.size(-1), M = x.numel() / N;
  check_input(x, x, "x");
  check_input(w, x, "weight");
  check_input(dy, x, "dy");
  check_input(rrms, x, "rrms");
  TORCH_CHECK(dy.sizes() == x.sizes() && dy.dtype() == x.dtype(), "dy must match x");
  TORCH_CHECK(w.dim() == 1 && w.size(0) == N && w.dtype() == x.dtype(), "weight must match x");
  TORCH_CHECK(rrms.numel() == M && rrms.scalar_type() == at::kFloat, "rrms must have one float per row");
  // Same heuristic as the Triton version
  const int64_t group_size = N <= 1024 ? 256 : N <= 4096 ? 128 : N <= 8192 ? 96 : 64;

  const c10::cuda::CUDAGuard guard(x.device());
  at::Tensor locks = at::zeros({2 * group_size}, x.options().dtype(at::kInt));
  at::Tensor partial_dw = at::zeros({group_size, N}, x.options());
  at::Tensor dx = at::empty_like(x);
  at::Tensor dw = at::empty_like(w);
  launch_backward(x.scalar_type(), dx.mutable_data_ptr(), dw.mutable_data_ptr(), partial_dw.mutable_data_ptr(),
                  dy.const_data_ptr(), x.const_data_ptr(), w.const_data_ptr(), rrms.const_data_ptr<float>(),
                  locks.mutable_data_ptr<int>(), M, N, group_size, c10::cuda::getCurrentCUDAStream());
  return {dx, dw};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward);
  m.def("backward", &backward);
}
