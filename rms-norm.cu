// CUDA C++ version of the Triton kernels in rms-norm.py, using the same algorithm:
// one block per row, with partial weight gradients accumulated under per-group locks.
// rms-norm.py compiles this file on first use with torch.utils.cpp_extension.load.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <tuple>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int MAX_WARPS = 8;

__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_float(float v) { return v; }

template <typename T> __device__ T from_float(float v);
template <> __device__ __forceinline__ __half from_float(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 from_float(float v) { return __float2bfloat16_rn(v); }
template <> __device__ __forceinline__ float from_float(float v) { return v; }

// VEC consecutive elements, moved with a single load or store instruction. VEC is
// 16 bytes' worth of elements if the row length allows it, otherwise 1.
template <typename T, int VEC>
struct alignas(sizeof(T) * VEC) Chunk {
  T v[VEC];
};

template <typename T, int VEC>
__device__ __forceinline__ Chunk<T, VEC> load_chunk(const T* row, int64_t chunk) {
  return reinterpret_cast<const Chunk<T, VEC>*>(row)[chunk];
}

template <typename T, int VEC>
__device__ __forceinline__ void store_chunk(T* row, int64_t chunk, const Chunk<T, VEC>& c) {
  reinterpret_cast<Chunk<T, VEC>*>(row)[chunk] = c;
}

// One row of an input, as seen by one thread. The thread handles the row's chunks
// threadIdx.x, threadIdx.x + blockDim.x, and so on, numbered by k.
//
// If CHUNKS > 0, each thread has at most CHUNKS chunks. Loops over k then unroll, and
// load() keeps the values in registers for get(). If CHUNKS is 0, the row is too long
// for that and get() loads from memory again.
template <typename T, int VEC, int CHUNKS>
struct Row {
  const T* ptr;
  Chunk<T, VEC> kept[CHUNKS > 0 ? CHUNKS : 1];

  __device__ __forceinline__ explicit Row(const T* ptr) : ptr(ptr) {}
  __device__ __forceinline__ Chunk<T, VEC> load(int k) {
    const auto chunk = load_chunk<T, VEC>(ptr, threadIdx.x + k * blockDim.x);
    if constexpr (CHUNKS > 0) kept[k] = chunk;
    return chunk;
  }
  __device__ __forceinline__ Chunk<T, VEC> get(int k) const {
    if constexpr (CHUNKS > 0) return kept[k];
    else return load_chunk<T, VEC>(ptr, threadIdx.x + k * blockDim.x);
  }
};

// Call body(k, chunk) for each chunk of the row that this thread handles
template <int CHUNKS, typename F>
__device__ __forceinline__ void for_each_chunk(int chunks, F&& body) {
  if constexpr (CHUNKS > 0) {
#pragma unroll
    for (int k = 0; k < CHUNKS; k++) {
      const int c = threadIdx.x + k * blockDim.x;
      if (c < chunks) body(k, c);
    }
  } else {
    for (int k = 0, c = threadIdx.x; c < chunks; k++, c += blockDim.x) body(k, c);
  }
}

// Sum v over all threads in the block. Every thread gets the result.
__device__ __forceinline__ float block_sum(float v) {
  __shared__ float warp_sums[MAX_WARPS];
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    v += __shfl_down_sync(0xffffffffu, v, offset);
  if (threadIdx.x % WARP_SIZE == 0) warp_sums[threadIdx.x / WARP_SIZE] = v;
  __syncthreads();
  float sum = 0.f;
  for (int i = 0; i < blockDim.x / WARP_SIZE; i++) sum += warp_sums[i];
  return sum;
}

template <typename T, int VEC, int CHUNKS>
__global__ void rms_norm_fwd_kernel(const T* __restrict__ X, T* __restrict__ Y, const T* __restrict__ W,
                                    float* __restrict__ Rrms, int N, float eps) {
  const int64_t row = blockIdx.x;
  const int chunks = N / VEC;
  Row<T, VEC, CHUNKS> xs(X + row * N);
  Y += row * N;
  // Compute sum of squares
  float sum = 0.f;
  for_each_chunk<CHUNKS>(chunks, [&](int k, int c) {
    const auto x = xs.load(k);
#pragma unroll
    for (int i = 0; i < VEC; i++) sum += to_float(x.v[i]) * to_float(x.v[i]);
  });
  const float rrms = 1.f / sqrtf(block_sum(sum) / N + eps);
  if (threadIdx.x == 0) Rrms[row] = rrms;
  // Normalize and scale by the weights
  for_each_chunk<CHUNKS>(chunks, [&](int k, int c) {
    const auto x = xs.get(k);
    const auto w = load_chunk<T, VEC>(W, c);
    Chunk<T, VEC> y;
#pragma unroll
    for (int i = 0; i < VEC; i++) y.v[i] = from_float<T>(to_float(x.v[i]) * rrms * to_float(w.v[i]));
    store_chunk<T, VEC>(Y, c, y);
  });
}

template <typename T, int VEC, int CHUNKS>
__global__ void rms_norm_bwd_dx_kernel(T* __restrict__ DX, const T* __restrict__ DY, T* __restrict__ DW,
                                       const T* __restrict__ X, const T* __restrict__ W,
                                       const float* __restrict__ Rrms, int* Locks, int N, int group_size) {
  const int64_t row = blockIdx.x;
  const int chunks = N / VEC;
  Row<T, VEC, CHUNKS> xs(X + row * N), dys(DY + row * N), ws(W);
  DX += row * N;
  const float rrms = Rrms[row];
  // Compute g . x, where g = w * dy
  float sum = 0.f;
  for_each_chunk<CHUNKS>(chunks, [&](int k, int c) {
    const auto x = xs.load(k), dy = dys.load(k), w = ws.load(k);
#pragma unroll
    for (int i = 0; i < VEC; i++) sum += to_float(w.v[i]) * to_float(dy.v[i]) * to_float(x.v[i]);
  });
  const float scale = rrms * rrms * rrms * block_sum(sum) / N;
  // Compute and write dx
  for_each_chunk<CHUNKS>(chunks, [&](int k, int c) {
    const auto x = xs.get(k), dy = dys.get(k), w = ws.get(k);
    Chunk<T, VEC> dx;
#pragma unroll
    for (int i = 0; i < VEC; i++)
      dx.v[i] = from_float<T>(rrms * to_float(w.v[i]) * to_float(dy.v[i]) - scale * to_float(x.v[i]));
    store_chunk<T, VEC>(DX, c, dx);
  });

  // Accumulate partial sums for dw. Rows in the same group share a partial sum, so
  // one thread takes the group's lock on behalf of the block.
  const int64_t group = row % group_size;
  DW += group * N;
  cuda::atomic_ref<int, cuda::thread_scope_device> lock(Locks[group]);
  int* count = Locks + group_size + group;
  if (threadIdx.x == 0)
    while (lock.exchange(1, cuda::memory_order_acquire) == 1) {}
  __syncthreads();
  // The first row to reach a partial sum writes it instead of adding to it
  const bool first = *count == 0;
  for_each_chunk<CHUNKS>(chunks, [&](int k, int c) {
    const auto x = xs.get(k), dy = dys.get(k);
    Chunk<T, VEC> dw;
    if (!first) dw = load_chunk<T, VEC>(DW, c);
#pragma unroll
    for (int i = 0; i < VEC; i++) {
      const float partial = to_float(dy.v[i]) * to_float(x.v[i]) * rrms;
      dw.v[i] = from_float<T>(first ? partial : partial + to_float(dw.v[i]));
    }
    store_chunk<T, VEC>(DW, c, dw);
  });
  // All threads must finish before the lock is released
  __syncthreads();
  if (threadIdx.x == 0) {
    *count = 1;
    lock.store(0, cuda::memory_order_release);
  }
}

// Sum the partial sums over the groups. Each thread handles one chunk of columns.
template <typename T, int VEC>
__global__ void rms_norm_bwd_dw_kernel(const T* __restrict__ DW, T* __restrict__ FINAL_DW, int groups, int N) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= N / VEC) return;
  float sum[VEC] = {};
  for (int64_t group = 0; group < groups; group++) {
    const auto dw = load_chunk<T, VEC>(DW + group * N, c);
#pragma unroll
    for (int i = 0; i < VEC; i++) sum[i] += to_float(dw.v[i]);
  }
  Chunk<T, VEC> out;
#pragma unroll
  for (int i = 0; i < VEC; i++) out.v[i] = from_float<T>(sum[i]);
  store_chunk<T, VEC>(FINAL_DW, c, out);
}

// Same heuristic as the Triton version
int threads_per_row(int64_t N) {
  int64_t block_size = 1;
  while (block_size < N) block_size *= 2;
  return WARP_SIZE * std::clamp<int64_t>(block_size / 256, 1, MAX_WARPS);
}

// Call fn(T{}, VEC) with the kernel element type for dtype and the widest usable VEC
template <typename F>
void dispatch(at::ScalarType dtype, int64_t N, std::initializer_list<const void*> ptrs, F&& fn) {
  auto with_type = [&](auto t) {
    constexpr int VEC = 16 / sizeof(t);
    bool aligned = N % VEC == 0;
    for (const void* p : ptrs) aligned &= reinterpret_cast<uintptr_t>(p) % 16 == 0;
    if (aligned) fn(t, std::integral_constant<int, VEC>{});
    else fn(t, std::integral_constant<int, 1>{});
  };
  switch (dtype) {
    case at::kHalf: return with_type(__half{});
    case at::kBFloat16: return with_type(__nv_bfloat16{});
    case at::kFloat: return with_type(float{});
    default: TORCH_CHECK(false, "rms_norm: unsupported dtype ", dtype);
  }
}

// Call fn(CHUNKS) with the kernel's CHUNKS argument, see Row
template <int VEC, typename F>
void dispatch_chunks(int64_t N, int threads, F&& fn) {
  const int64_t chunks = (N / VEC + threads - 1) / threads;  // per thread
  if (VEC == 1 || chunks > 8) fn(std::integral_constant<int, 0>{});
  else if (chunks <= 1) fn(std::integral_constant<int, 1>{});
  else if (chunks <= 2) fn(std::integral_constant<int, 2>{});
  else if (chunks <= 4) fn(std::integral_constant<int, 4>{});
  else fn(std::integral_constant<int, 8>{});
}

void check_input(const at::Tensor& t, const at::Tensor& x, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == x.device(), name, " must be on the same CUDA device as x");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_kernel_launch() {
  const cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "rms_norm: kernel launch failed: ", cudaGetErrorString(err));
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
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  dispatch(x.scalar_type(), N, {x.const_data_ptr(), w.const_data_ptr(), y.const_data_ptr()}, [&](auto t, auto vec) {
    using T = decltype(t);
    constexpr int VEC = decltype(vec)::value;
    const int threads = threads_per_row(N);
    dispatch_chunks<VEC>(N, threads, [&](auto chunks) {
      rms_norm_fwd_kernel<T, VEC, decltype(chunks)::value><<<M, threads, 0, stream>>>(
          static_cast<const T*>(x.const_data_ptr()), static_cast<T*>(y.mutable_data_ptr()),
          static_cast<const T*>(w.const_data_ptr()), rrms.mutable_data_ptr<float>(), N, eps);
    });
  });
  check_kernel_launch();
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
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  dispatch(x.scalar_type(), N,
           {x.const_data_ptr(), w.const_data_ptr(), dy.const_data_ptr(), dx.const_data_ptr(), dw.const_data_ptr(),
            partial_dw.const_data_ptr()},
           [&](auto t, auto vec) {
    using T = decltype(t);
    constexpr int VEC = decltype(vec)::value;
    constexpr int DW_THREADS = 128;
    const int threads = threads_per_row(N);
    dispatch_chunks<VEC>(N, threads, [&](auto chunks) {
      rms_norm_bwd_dx_kernel<T, VEC, decltype(chunks)::value><<<M, threads, 0, stream>>>(
          static_cast<T*>(dx.mutable_data_ptr()), static_cast<const T*>(dy.const_data_ptr()),
          static_cast<T*>(partial_dw.mutable_data_ptr()), static_cast<const T*>(x.const_data_ptr()),
          static_cast<const T*>(w.const_data_ptr()), rrms.const_data_ptr<float>(), locks.mutable_data_ptr<int>(), N,
          group_size);
    });
    rms_norm_bwd_dw_kernel<T, VEC><<<(N / VEC + DW_THREADS - 1) / DW_THREADS, DW_THREADS, 0, stream>>>(
        static_cast<const T*>(partial_dw.const_data_ptr()), static_cast<T*>(dw.mutable_data_ptr()),
        std::min(group_size, M), N);
  });
  check_kernel_launch();
  return {dx, dw};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward);
  m.def("backward", &backward);
}
