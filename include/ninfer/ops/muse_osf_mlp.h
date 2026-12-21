#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace ninfer::ops::muse_glimmer {

// Online Subspace-Factored MLP (OSF-MLP) on Volta HMMA.F16 Tensor Cores:
//   1. Fast Tensor-Core CholeskyQR2 (~2.1 ms/pass vs 9 ms FP32 Ssyrk/Strsm!)
//   2. OSF-MLP-GateUp: Z[M, r] = X @ Q, W_r = W_gu @ Q, H = SwiGLU(Z @ W_r^T)
//   3. OSF-MLP-Down:   Y_sub = H_sub @ W_dn -> Q_out = orth(Y_sub^T),
//                      W_dn_r = Q_out @ W_dn, U = H @ W_dn_r^T, Out = U @ Q_out
struct OsfMlpState {
    void* arena       = nullptr;
    std::size_t bytes = 0;
    int max_m         = 0;
    int max_r         = 0;
    int h_dim         = 6656;

    half* omega_f16   = nullptr; // [max_r, h_dim] RowMajor == [h_dim, max_r] ColMajor
    half* x_sub_f16   = nullptr; // [4096, 19968] RowMajor (reused for H_sub in mlp_dn!)
    half* s_sub_f16   = nullptr; // [4096, max_r] RowMajor
    half* y_f16       = nullptr; // [max_r, h_dim] RowMajor == [h_dim, max_r] ColMajor
    half* q_f16       = nullptr; // [max_r, h_dim] RowMajor == [h_dim, max_r] ColMajor
    float* b_f32      = nullptr; // [max_r, max_r] ColMajor (Gram / Cholesky L)
    float* linv_f32   = nullptr; // [max_r, max_r] ColMajor (L^{-1})
    half* linv_f16    = nullptr; // [max_r, max_r] ColMajor (FP16 L^{-1} for Tensor Core Q = Y @ L^{-T})
    half* z_f16       = nullptr; // [max_m, max_r] RowMajor
};

std::size_t osf_mlp_workspace_bytes(int max_m, int max_r, int h_dim = 6656,
                                    int inter = 19968) noexcept;

void osf_mlp_bind(OsfMlpState& st, void* device_buf, int max_m, int max_r, int h_dim, int inter,
                  cudaStream_t stream);

void osf_mlp_gate_up_swiglu(cublasHandle_t cublas, OsfMlpState& st, const half* x_f16,
                            const half* w_gu_f16, half* h_out_f16, float* inv_sh, int m, int inter,
                            int h_dim, int rank, int tile_mode, half* w_r_scratch,
                            cudaStream_t stream, bool fast_q0 = false);

void osf_mlp_down_proj(cublasHandle_t cublas, OsfMlpState& st, const half* h_f16,
                       const half* w_dn_f16, half* out_f16, int m, int inter, int h_dim, int rank,
                       int tile_mode, half* w_r_scratch, cudaStream_t stream);

} // namespace ninfer::ops::muse_glimmer
