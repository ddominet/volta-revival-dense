#pragma once
// Ridge fill (after RidgeFill, arXiv 2611.09709): for prompt tokens far from the end, the layers from
// `split` on are not run. Linear maps fitted offline predict the keys and values those layers would
// have cached from the hidden state entering the split layer. The maps go straight to K and V (512
// values) rather than to the layer's 6,656-wide input: a ridge fit is linear in its targets, so both
// give the same K and V, at 1/13 of the size and work.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ninfer::ops::muse_glimmer {

// dst[r][c] = float(src[r * src_stride + src_offset + c]) for c < cols
void ridge_half_to_float(const half* src, int src_stride, int src_offset, int cols, int rows,
                         float* dst, cudaStream_t stream);

// qkvg[r * stride + offset + c] = pred[r][c] * scale[c] + bias[c]
void ridge_scatter_kv(const half* pred, const float* scale, const float* bias, int cols, int rows,
                      half* qkvg, int stride, int offset, cudaStream_t stream);

} // namespace ninfer::ops::muse_glimmer
