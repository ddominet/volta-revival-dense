#include "ninfer/ops/muse_ridge.h"

#include "core/device.h"

namespace ninfer::ops::muse_glimmer {
namespace {

__global__ void half_to_float_kernel(const half* __restrict__ src, int stride, int offset, int cols,
                                     float* __restrict__ dst) {
    const std::int64_t r = blockIdx.x;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        dst[r * cols + c] = __half2float(src[r * stride + offset + c]);
    }
}

__global__ void scatter_kv_kernel(const half* __restrict__ pred, const float* __restrict__ scale,
                                  const float* __restrict__ bias, int cols,
                                  half* __restrict__ qkvg, int stride, int offset) {
    const std::int64_t r = blockIdx.x;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        qkvg[r * stride + offset + c] =
            __float2half_rn(fmaf(__half2float(pred[r * cols + c]), scale[c], bias[c]));
    }
}

} // namespace

void ridge_half_to_float(const half* src, int src_stride, int src_offset, int cols, int rows,
                         float* dst, cudaStream_t stream) {
    half_to_float_kernel<<<rows, 256, 0, stream>>>(src, src_stride, src_offset, cols, dst);
    CUDA_CHECK(cudaGetLastError());
}

void ridge_scatter_kv(const half* pred, const float* scale, const float* bias, int cols, int rows,
                      half* qkvg, int stride, int offset, cudaStream_t stream) {
    scatter_kv_kernel<<<rows, 256, 0, stream>>>(pred, scale, bias, cols, qkvg, stride, offset);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::muse_glimmer
