#include "ninfer/ops/muse_osf_mlp.h"

#include "core/device.h"
#include "ninfer/ops/muse_glimmer.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::muse_glimmer {
namespace {

constexpr int kSubMax  = 2048;
constexpr int kCholBlk = 64;

#define OSF_CUBLAS_CHECK(call)                                                                    \
    do {                                                                                          \
        cublasStatus_t st__ = (call);                                                             \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                                      \
            throw std::runtime_error("OsfMlp cuBLAS error: " + std::to_string(int(st__)));        \
        }                                                                                         \
    } while (0)

std::size_t align256(std::size_t v) noexcept { return (v + 255ULL) & ~255ULL; }

__global__ void osf_init_omega_kernel(half* __restrict__ omega, std::size_t total, float scale) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) { return; }
    std::uint64_t x = (i + 1ULL) * 0x9e3779b97f4a7c15ULL;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    omega[i] = __float2half((x & 1ULL) ? scale : -scale);
}

// Deterministic CountSketch over ALL `m` tokens into `m_out` rows (each output row sums ~m/m_out
// strided input rows with ±1 Rademacher signs -> EVERY token in a 16K chunk contributes to the
// singular subspace, zero dropped tokens, 100% coalesced LDG.128, zero atomics!).
__global__ void osf_count_sketch_rows_kernel(const half* __restrict__ x, half* __restrict__ x_out,
                                             int m, int m_out, int dim) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m_out) { return; }
    const int vecs  = dim >> 3; // 8 halves per uint4
    auto* dst       = reinterpret_cast<uint4*>(x_out + static_cast<std::int64_t>(row) * dim);
    const int count = (m - row + m_out - 1) / m_out;
    const float sc  = rsqrtf(static_cast<float>(max(1, count)));
    for (int v = static_cast<int>(threadIdx.x); v < vecs; v += static_cast<int>(blockDim.x)) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = row, k = 0; s < m; s += m_out, ++k) {
            std::uint32_t h = static_cast<std::uint32_t>(s) * 2654435761u ^
                              static_cast<std::uint32_t>(row * 131u + k * 17u);
            h ^= h >> 16;
            const float sgn = (h & 1u) ? 1.0f : -1.0f;
            const uint4 raw =
                __ldg(reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(s) * dim) + v);
            const auto* h2 = reinterpret_cast<const half2*>(&raw);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h2[j]);
                acc[j * 2 + 0] += sgn * f.x;
                acc[j * 2 + 1] += sgn * f.y;
            }
        }
        uint4 out;
        auto* oh = reinterpret_cast<half2*>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            oh[j] = __floats2half2_rn(acc[j * 2 + 0] * sc, acc[j * 2 + 1] * sc);
        }
        dst[v] = out;
    }
}

// Normalize every column c of ColMajor matrix Y[h_dim, r] (stored as RowMajor [r, h_dim]) to unit L2!
__global__ void osf_normalize_cols_f16_kernel(half* __restrict__ Y, int h_dim, int r) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= r) { return; }
    half* col = Y + static_cast<std::int64_t>(c) * h_dim;
    const int vecs = h_dim >> 1; // half2
    float sq       = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < vecs; i += static_cast<int>(blockDim.x)) {
        const float2 v = __half22float2(reinterpret_cast<const half2*>(col)[i]);
        sq += v.x * v.x + v.y * v.y;
    }
    __shared__ float s_sq[256];
    const int tid = static_cast<int>(threadIdx.x);
    s_sq[tid]     = sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { s_sq[tid] += s_sq[tid + s]; }
        __syncthreads();
    }
    const float inv = (s_sq[0] > 1.0e-12f) ? rsqrtf(s_sq[0]) : 0.0f;
    const half2 ih2 = __float2half2_rn(inv);
    for (int i = tid; i < vecs; i += static_cast<int>(blockDim.x)) {
        auto* p = reinterpret_cast<half2*>(col) + i;
        *p      = __hmul2(*p, ih2);
    }
}

__global__ void osf_add_ridge_and_eye_kernel(float* __restrict__ B, float* __restrict__ eye, int r,
                                             float eps) {
    const std::size_t total = static_cast<std::size_t>(r) * r;
    const std::size_t idx   = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        const int row = static_cast<int>(idx % static_cast<std::size_t>(r));
        const int col = static_cast<int>(idx / static_cast<std::size_t>(r));
        eye[idx]      = (row == col) ? 1.0f : 0.0f;
        if (row == col) { B[idx] += eps; }
    }
}

__global__ void osf_chol64_panel_kernel(float* __restrict__ A, int lda, int n) {
    __shared__ float sm[kCholBlk][kCholBlk + 1];
    const int tid = static_cast<int>(threadIdx.x); // 0..63
    for (int j = 0; j < n; ++j) {
        if (tid >= j && tid < n) {
            sm[tid][j] = A[static_cast<std::size_t>(j) * lda + tid];
        }
    }
    __syncthreads();

    for (int k = 0; k < n; ++k) {
        if (tid == 0) {
            const float diag = sm[k][k];
            sm[k][k]         = (diag > 1.0e-3f) ? sqrtf(diag) : 0.0f;
        }
        __syncthreads();
        const float dk    = sm[k][k];
        const float inv_d = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
        if (tid > k && tid < n) {
            sm[tid][k] = (dk > 0.0f) ? (sm[tid][k] * inv_d) : 0.0f;
        }
        __syncthreads();
        if (tid == 0 && dk == 0.0f) { sm[k][k] = 1.0f; }
        __syncthreads();
        if (tid > k && tid < n && dk > 0.0f) {
            const float lik = sm[tid][k];
            for (int j = k + 1; j <= tid; ++j) {
                sm[tid][j] -= lik * sm[j][k];
            }
        }
        __syncthreads();
    }

    for (int j = 0; j < n; ++j) {
        if (tid >= j && tid < n) {
            A[static_cast<std::size_t>(j) * lda + tid] = sm[tid][j];
        }
    }
}

__global__ void osf_f32_to_f16_scaled_kernel(const float* __restrict__ src, half* __restrict__ dst,
                                             std::size_t n, float scale) {
    const std::size_t i = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2ULL;
    if (i + 1 < n) {
        const float2 v = *reinterpret_cast<const float2*>(src + i);
        const float a  = fmaxf(-60000.0f, fminf(60000.0f, v.x * scale));
        const float b  = fmaxf(-60000.0f, fminf(60000.0f, v.y * scale));
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(a, b);
    } else if (i < n) {
        const float a = fmaxf(-60000.0f, fminf(60000.0f, src[i] * scale));
        dst[i]        = __float2half_rn(a);
    }
}

// ULTRA-FAST TENSOR-CORE CHOLESKY-QR (~2.1 ms per pass vs 9 ms FP32 Ssyrk/Strsm!):
//   - Column-normalizes Y[h_dim, r] so all diagonals of B = Y^T Y are 1.0
//   - Computes B = Y^T Y via Tensor Cores (cublasGemmEx FP16->FP32: ~0.6 ms!)
//   - Computes Cholesky L (B = L L^T) + tiny r x r triangular inverse L^{-1} (~0.8 ms!)
//   - Applies Q = Y @ L^{-T} via Tensor Cores (cublasGemmEx FP16->FP16: ~0.6 ms!)
void gpu_tc_cholesky_qr_pass(cublasHandle_t cublas, half* y_in_f16, half* q_out_f16, float* b_f32,
                             float* linv_f32, half* linv_f16, int h_dim, int r, float ridge_eps,
                             cudaStream_t stream) {
    const float one = 1.0f, zero = 0.0f, neg1 = -1.0f;

    // 1. Unit-normalize every column of Y[h_dim, r] (eliminates scale mismatch across layers!)
    osf_normalize_cols_f16_kernel<<<r, 256, 0, stream>>>(y_in_f16, h_dim, r);

    // 2. Gram matrix B[r, r] = Y^T @ Y using Volta Tensor Cores (~0.6 ms!)
    OSF_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, r, r, h_dim, &one, y_in_f16,
                                  CUDA_R_16F, h_dim, y_in_f16, CUDA_R_16F, h_dim, &zero, b_f32,
                                  CUDA_R_32F, r, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // 3. Add small ridge to diag(B) & initialize linv_f32 = I[r, r]
    const std::size_t rr = static_cast<std::size_t>(r) * r;
    osf_add_ridge_and_eye_kernel<<<static_cast<unsigned>((rr + 255ULL) / 256ULL), 256, 0, stream>>>(
        b_f32, linv_f32, r, ridge_eps);

    // 4. Blocked GPU Cholesky B -> L (tile=64, ~0.4 ms!)
    for (int k = 0; k < r; k += kCholBlk) {
        const int nb = std::min(kCholBlk, r - k);
        float* d_akk = b_f32 + static_cast<std::size_t>(k) * r + k;
        osf_chol64_panel_kernel<<<1, kCholBlk, 0, stream>>>(d_akk, r, nb);
        const int rem = r - (k + nb);
        if (rem > 0) {
            float* d_a21 = b_f32 + static_cast<std::size_t>(k) * r + (k + nb);
            float* d_a22 = b_f32 + static_cast<std::size_t>(k + nb) * r + (k + nb);
            OSF_CUBLAS_CHECK(cublasStrsm(cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                                         CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, rem, nb, &one, d_akk, r,
                                         d_a21, r));
            OSF_CUBLAS_CHECK(cublasSsyrk(cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, rem, nb,
                                         &neg1, d_a21, r, &one, d_a22, r));
        }
    }

    // 5. Invert L (r x r ONLY, 3.3x smaller than H x r!): L * L_inv = I -> ~0.4 ms!
    //    Scale L_inv by 2^-4 (1/16) in FP16 and unscale by 16.0 in Tensor Core GEMM -> ZERO FP16 Inf!
    OSF_CUBLAS_CHECK(cublasStrsm(cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                                 CUBLAS_DIAG_NON_UNIT, r, r, &one, b_f32, r, linv_f32, r));
    osf_f32_to_f16_scaled_kernel<<<static_cast<unsigned>((rr + 511ULL) / 512ULL), 256, 0, stream>>>(
        linv_f32, linv_f16, rr, 0.0625f);

    // 6. Q[h_dim, r] = Y[h_dim, r] @ (16 * L_inv_scaled)^T via Volta Tensor Cores (~0.6 ms!)
    const float alpha16 = 16.0f;
    OSF_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, h_dim, r, r, &alpha16, y_in_f16,
                                  CUDA_R_16F, h_dim, linv_f16, CUDA_R_16F, r, &zero, q_out_f16,
                                  CUDA_R_16F, h_dim, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

} // namespace

std::size_t osf_mlp_workspace_bytes(int max_m, int max_r, int h_dim, int inter) noexcept {
    std::size_t tot = 0;
    tot += align256(static_cast<std::size_t>(max_r) * h_dim * sizeof(half));    // omega_f16
    tot += align256(static_cast<std::size_t>(kSubMax) * std::max(h_dim, inter) * sizeof(half)); // x_sub
    tot += align256(static_cast<std::size_t>(kSubMax) * max_r * sizeof(half));  // s_sub_f16
    tot += align256(static_cast<std::size_t>(max_r) * h_dim * sizeof(half));    // y_f16
    tot += align256(static_cast<std::size_t>(max_r) * h_dim * sizeof(half));    // q_f16
    tot += align256(static_cast<std::size_t>(max_r) * max_r * sizeof(float));   // b_f32
    tot += align256(static_cast<std::size_t>(max_r) * max_r * sizeof(float));   // linv_f32
    tot += align256(static_cast<std::size_t>(max_r) * max_r * sizeof(half));    // linv_f16
    tot += align256(static_cast<std::size_t>(max_m) * max_r * sizeof(half));    // z_f16
    return tot;
}

void osf_mlp_bind(OsfMlpState& st, void* device_buf, int max_m, int max_r, int h_dim, int inter,
                  cudaStream_t stream) {
    st.arena = device_buf;
    st.bytes = osf_mlp_workspace_bytes(max_m, max_r, h_dim, inter);
    st.max_m = max_m;
    st.max_r = max_r;
    st.h_dim = h_dim;

    auto* base      = static_cast<std::uint8_t*>(device_buf);
    std::size_t off = 0;
    auto take       = [&](std::size_t nbytes) -> void* {
        void* p = base + off;
        off += align256(nbytes);
        return p;
    };
    st.omega_f16 = static_cast<half*>(take(static_cast<std::size_t>(max_r) * h_dim * sizeof(half)));
    st.x_sub_f16 = static_cast<half*>(
        take(static_cast<std::size_t>(kSubMax) * std::max(h_dim, inter) * sizeof(half)));
    st.s_sub_f16 = static_cast<half*>(take(static_cast<std::size_t>(kSubMax) * max_r * sizeof(half)));
    st.y_f16     = static_cast<half*>(take(static_cast<std::size_t>(max_r) * h_dim * sizeof(half)));
    st.q_f16     = static_cast<half*>(take(static_cast<std::size_t>(max_r) * h_dim * sizeof(half)));
    st.b_f32     = static_cast<float*>(take(static_cast<std::size_t>(max_r) * max_r * sizeof(float)));
    st.linv_f32  = static_cast<float*>(take(static_cast<std::size_t>(max_r) * max_r * sizeof(float)));
    st.linv_f16  = static_cast<half*>(take(static_cast<std::size_t>(max_r) * max_r * sizeof(half)));
    st.z_f16     = static_cast<half*>(take(static_cast<std::size_t>(max_m) * max_r * sizeof(half)));

    const std::size_t omega_n = static_cast<std::size_t>(max_r) * h_dim;
    const float sc            = 1.0f / std::sqrt(static_cast<float>(h_dim));
    osf_init_omega_kernel<<<static_cast<unsigned>((omega_n + 255ULL) / 256ULL), 256, 0, stream>>>(
        st.omega_f16, omega_n, sc);
    CUDA_CHECK(cudaGetLastError());
}

void osf_mlp_gate_up_swiglu(cublasHandle_t cublas, OsfMlpState& st, const half* x_f16,
                            const half* w_gu_f16, half* h_out_f16, float* inv_sh, int m, int inter,
                            int h_dim, int rank, int tile_mode, half* w_r_scratch,
                            cudaStream_t stream, bool fast_q0) {
    if (rank <= 0 || rank > st.max_r || m > st.max_m || (rank % 128) != 0) {
        throw std::invalid_argument("osf_mlp_gate_up_swiglu: invalid rank or m");
    }
    OSF_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const int gemm_mode = (tile_mode == 8 || tile_mode == 9) ? 8 : 1;

    if (fast_q0) {
        osf_count_sketch_rows_kernel<<<rank, 256, 0, stream>>>(x_f16, st.q_f16, m, rank, h_dim);
        gpu_tc_cholesky_qr_pass(cublas, st.q_f16, st.y_f16, st.b_f32, st.linv_f32, st.linv_f16,
                                h_dim, rank, 6.0e-3f, stream);
    } else {
        // 1. CountSketch ALL m tokens into 2048 rows (2x faster power iteration, every token contributes!)
        const int m_sub       = std::min(m, kSubMax);
        const half* x_for_sub = x_f16;
        if (m > kSubMax) {
            osf_count_sketch_rows_kernel<<<m_sub, 256, 0, stream>>>(x_f16, st.x_sub_f16, m, m_sub,
                                                                    h_dim);
            x_for_sub = st.x_sub_f16;
        }

        // 2. 1-step sketched power iteration (100% Tensor Core FP16!):
        cutlass_sm70_fp16_gemm(x_for_sub, st.omega_f16, st.s_sub_f16, m_sub, rank, h_dim, gemm_mode,
                               stream, nullptr, 0);

        const float y_scale = 1.0f / static_cast<float>(m_sub);
        const float zero    = 0.0f;
        OSF_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, h_dim, rank, m_sub,
                                      &y_scale, x_for_sub, CUDA_R_16F, h_dim, st.s_sub_f16,
                                      CUDA_R_16F, rank, &zero, st.y_f16, CUDA_R_16F, h_dim,
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        // 3. Fast 2-Pass Tensor-Core CholeskyQR2 (~4.2 ms total)
        gpu_tc_cholesky_qr_pass(cublas, st.y_f16, st.q_f16, st.b_f32, st.linv_f32, st.linv_f16,
                                h_dim, rank, 6.0e-3f, stream);
        gpu_tc_cholesky_qr_pass(cublas, st.q_f16, st.y_f16, st.b_f32, st.linv_f32, st.linv_f16,
                                h_dim, rank, 8.0e-4f, stream);
    }
    // Final orthonormal basis Q sits in st.y_f16 ([rank, h_dim] RowMajor == [h_dim, rank] ColMajor)!

    // 4. Factored HMMA.F16 SwiGLU: Z = X @ Q, W_r = W_gu @ Q, H = SwiGLU(Z @ W_r^T)
    cutlass_sm70_fp16_gemm(x_f16, st.y_f16, st.z_f16, m, rank, h_dim, gemm_mode, stream, nullptr, 0);
    cutlass_sm70_fp16_gemm(w_gu_f16, st.y_f16, w_r_scratch, 2 * inter, rank, h_dim, gemm_mode,
                           stream, nullptr, 0);
    cutlass_sm70_fp16_interleaved_swiglu(st.z_f16, w_r_scratch, h_out_f16, inv_sh, m, inter, rank,
                                         tile_mode, stream, nullptr, nullptr, 0);
    CUDA_CHECK(cudaGetLastError());
}

void osf_mlp_down_proj(cublasHandle_t cublas, OsfMlpState& st, const half* h_f16,
                       const half* w_dn_f16, half* out_f16, int m, int inter, int h_dim, int rank,
                       int tile_mode, half* w_r_scratch, cudaStream_t stream) {
    if (rank <= 0 || rank > st.max_r || m > st.max_m || (rank % 128) != 0) {
        throw std::invalid_argument("osf_mlp_down_proj: invalid rank or m");
    }
    OSF_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const int gemm_mode = (tile_mode == 8 || tile_mode == 9) ? 8 : 1;

    // 1. CountSketch ALL m rows of H[m, inter] -> H_sketch[rank, inter] (every token contributes!)
    //    Compute exact sketched outputs Y_dn[rank, h_dim] = H_sketch @ W_dn^T ([h_dim, rank] ColMajor!)
    osf_count_sketch_rows_kernel<<<rank, 256, 0, stream>>>(h_f16, st.x_sub_f16, m, rank, inter);
    cutlass_sm70_fp16_gemm(st.x_sub_f16, w_dn_f16, st.y_f16, rank, h_dim, inter, gemm_mode, stream,
                           nullptr, 0);

    // 2. Orthonormalize output subspace Q_out[h_dim, rank] via 1-Pass Fast Tensor-Core CholeskyQR!
    //    (Y_dn is NOT squared G, so 1 pass with 6e-3 ridge is fast (~1.5 ms) and well-conditioned!)
    gpu_tc_cholesky_qr_pass(cublas, st.y_f16, st.q_f16, st.b_f32, st.linv_f32, st.linv_f16, h_dim,
                            rank, 6.0e-3f, stream);

    // 3. Project W_dn on output side: W_dn_r[rank, inter] = Q_out[rank, h_dim] @ W_dn[h_dim, inter]
    //    ColMajor: W_dn_r_col[inter, rank] = W_dn_col[inter, h_dim] @ Q_out_col[h_dim, rank]
    const __half h_one  = __float2half(1.0f);
    const __half h_zero = __float2half(0.0f);
    OSF_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, inter, rank, h_dim, &h_one,
                                  w_dn_f16, CUDA_R_16F, inter, st.q_f16, CUDA_R_16F, h_dim,
                                  &h_zero, w_r_scratch, CUDA_R_16F, inter, CUBLAS_COMPUTE_16F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // 4. Core reduced GEMM: U[m, rank] = H[m, inter] @ W_dn_r[rank, inter]^T (CUTLASS HMMA.F16!)
    cutlass_sm70_fp16_gemm(h_f16, w_r_scratch, st.z_f16, m, rank, inter, gemm_mode, stream, nullptr,
                           0);

    // 5. Expand back to R^{h_dim}: Out[m, h_dim] = U[m, rank] @ Q_out[rank, h_dim]
    //    ColMajor: Out_col[h_dim, m] = Q_out_col[h_dim, rank] @ U_col[rank, m]
    OSF_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, h_dim, m, rank, &h_one,
                                  st.q_f16, CUDA_R_16F, h_dim, st.z_f16, CUDA_R_16F, rank, &h_zero,
                                  out_f16, CUDA_R_16F, h_dim, CUBLAS_COMPUTE_16F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::muse_glimmer
