#pragma once
// Ridge fill state: calibration capture (Gram matrices) and the fitted maps. See muse_ridge.h.

#include "core/device.h"
#include "ninfer/ops/muse_ridge.h"

#include <cublas_v2.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::targets::muse_glimmer {

struct RidgeState {
    static constexpr int kD = 6656, kOut = 512, kLayers = 52;
    static constexpr std::size_t kMapBytes = static_cast<std::size_t>(kOut) * kD * sizeof(half);

    // --- maps ---
    struct Maps {
        int split = 0;
        std::unique_ptr<DeviceBuffer> w;  // [layers][512][6656] FP16
        std::unique_ptr<DeviceBuffer> sb; // [layers][2][512] FP32: scale, bias
    };
    std::vector<Maps> maps;
    std::unique_ptr<DeviceBuffer> pred; // [chunk][512] FP16
    int split = 0;                      // active split (0 = off)
    int tail  = 4096;                   // prompt tokens at the end that run every layer
    bool images = false;                // also fill prompts with images (maps fitted with image tokens)
    int min_new = 5120;                 // only for prompts with at least this many uncached tokens
    bool filling = false;               // the current chunk stops at `split`

    // Logical position up to which a prompt [cached, prompt_len) is filled (0 = run it exactly).
    int fill_end(int cached, int prompt_len) const {
        if (split <= 0 || prompt_len - cached < std::max(min_new, tail + 1024)) { return 0; }
        return (prompt_len - tail) / 64 * 64;
    }

    const Maps* find(int s) const {
        for (const auto& m : maps) { if (m.split == s) { return &m; } }
        return nullptr;
    }

    void load(const std::string& path, int chunk) {
        std::ifstream f(path, std::ios::binary);
        std::int32_t hdr[2] = {0, 0};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!f || hdr[0] != 0x31474452) { throw std::runtime_error("ridge: bad map file " + path); }
        for (int i = 0; i < hdr[1]; ++i) {
            std::int32_t s = 0;
            f.read(reinterpret_cast<char*>(&s), 4);
            if (!f || s <= 0 || s >= kLayers) { throw std::runtime_error("ridge: bad split"); }
            Maps m;
            m.split     = s;
            const std::size_t n = static_cast<std::size_t>(kLayers - s);
            std::vector<char> w(n * kMapBytes), sb(n * 2 * kOut * sizeof(float));
            f.read(w.data(), static_cast<std::streamsize>(w.size()));
            f.read(sb.data(), static_cast<std::streamsize>(sb.size()));
            if (!f) { throw std::runtime_error("ridge: truncated map file"); }
            m.w  = std::make_unique<DeviceBuffer>(w.size());
            m.sb = std::make_unique<DeviceBuffer>(sb.size());
            CUDA_CHECK(cudaMemcpy(m.w->p, w.data(), w.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(m.sb->p, sb.data(), sb.size(), cudaMemcpyHostToDevice));
            maps.push_back(std::move(m));
        }
        pred = std::make_unique<DeviceBuffer>(static_cast<std::size_t>(chunk) * kOut * sizeof(half));
    }

    // --- capture ---
    bool capturing = false;
    std::vector<int> cap_splits;
    std::int64_t cap_rows = 0;
    cublasHandle_t blas   = nullptr;
    std::unique_ptr<DeviceBuffer> x, y, ones;          // [splits][chunk][d], [chunk][512], [chunk]
    std::unique_ptr<DeviceBuffer> xtx, xs, xty, ys;    // sums
    int cap_chunk = 0, pairs = 0;

    static std::size_t zu(std::int64_t v) { return static_cast<std::size_t>(v); }
    int pair_index(int si, int l) const {
        int p = 0;
        for (int i = 0; i < si; ++i) { p += kLayers - cap_splits[zu(i)]; }
        return p + l - cap_splits[zu(si)];
    }
    void zero() {
        const std::size_t ns = cap_splits.size();
        CUDA_CHECK(cudaMemset(xtx->p, 0, ns * kD * kD * 4));
        CUDA_CHECK(cudaMemset(xs->p, 0, ns * kD * 4));
        CUDA_CHECK(cudaMemset(xty->p, 0, zu(pairs) * kD * kOut * 4));
        CUDA_CHECK(cudaMemset(ys->p, 0, zu(kLayers) * 2 * kOut * 4));
        cap_rows = 0;
    }
    void capture_begin(const std::vector<int>& splits, int chunk) {
        cap_splits = splits;
        cap_chunk  = chunk;
        pairs      = 0;
        for (int s : splits) { pairs += kLayers - s; }
        const std::size_t ns = splits.size();
        x    = std::make_unique<DeviceBuffer>(ns * zu(chunk) * kD * 4);
        y    = std::make_unique<DeviceBuffer>(2 * zu(chunk) * kOut * 4);
        ones = std::make_unique<DeviceBuffer>(zu(chunk) * 4);
        xtx  = std::make_unique<DeviceBuffer>(ns * kD * kD * 4);
        xs   = std::make_unique<DeviceBuffer>(ns * kD * 4);
        xty  = std::make_unique<DeviceBuffer>(zu(pairs) * kD * kOut * 4);
        ys   = std::make_unique<DeviceBuffer>(zu(kLayers) * 2 * kOut * 4);
        std::vector<float> o(zu(chunk), 1.0f);
        CUDA_CHECK(cudaMemcpy(ones->p, o.data(), o.size() * 4, cudaMemcpyHostToDevice));
        if (blas == nullptr && cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("ridge: cublasCreate");
        }
        zero();
        capturing = true;
    }
    static void ck(cublasStatus_t s) {
        if (s != CUBLAS_STATUS_SUCCESS) { throw std::runtime_error("ridge: cuBLAS " + std::to_string(int(s))); }
    }
    static float* at(const std::unique_ptr<DeviceBuffer>& b, std::size_t off) {
        return static_cast<float*>(b->p) + off;
    }
    void on_input(int l, const half* x_f16, int m, cudaStream_t st) {
        for (std::size_t si = 0; si < cap_splits.size(); ++si) {
            if (cap_splits[si] != l) { continue; }
            float* X = at(x, si * zu(cap_chunk) * kD);
            ops::muse_glimmer::ridge_half_to_float(x_f16, kD, 0, kD, m, X, st);
            const float one = 1.0f;
            ck(cublasSetStream(blas, st));
            ck(cublasSsyrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, kD, m, &one, X, kD, &one,
                           at(xtx, si * kD * kD), kD));
            ck(cublasSgemv(blas, CUBLAS_OP_N, kD, m, &one, X, kD, at(ones, 0), 1, &one,
                           at(xs, si * kD), 1));
        }
    }
    void on_qkvg(int l, const half* qkvg, int stride, int offset, int m, cudaStream_t st) {
        float* Y       = at(y, 0);
        const float one = 1.0f, zero_f = 0.0f;
        bool have = false;
        for (std::size_t si = 0; si < cap_splits.size(); ++si) {
            if (l < cap_splits[si]) { continue; }
            ck(cublasSetStream(blas, st));
            if (!have) {
                ops::muse_glimmer::ridge_half_to_float(qkvg, stride, offset, kOut, m, Y, st);
                ck(cublasSgemv(blas, CUBLAS_OP_N, kOut, m, &one, Y, kOut, at(ones, 0), 1, &one,
                               at(ys, zu(l) * 2 * kOut), 1));
                float* Y2 = at(y, zu(cap_chunk) * kOut);
                ck(cublasSdgmm(blas, CUBLAS_SIDE_LEFT, m * kOut, 1, Y, m * kOut, Y, 1, Y2, m * kOut));
                ck(cublasSgemv(blas, CUBLAS_OP_N, kOut, m, &one, Y2, kOut, at(ones, 0), 1, &one,
                               at(ys, (zu(l) * 2 + 1) * kOut), 1));
                have = true;
            }
            (void)zero_f;
            ck(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, kD, kOut, m, &one,
                           at(x, si * zu(cap_chunk) * kD), kD, Y, kOut, &one,
                           at(xty, zu(pair_index(static_cast<int>(si), l)) * kD * kOut), kD));
        }
    }
    void capture_dump(const std::string& path) {
        CUDA_CHECK(cudaDeviceSynchronize());
        std::ofstream f(path, std::ios::binary);
        const std::int64_t h[2] = {cap_rows, static_cast<std::int64_t>(cap_splits.size())};
        f.write(reinterpret_cast<const char*>(h), sizeof(h));
        for (int s : cap_splits) { const std::int64_t v = s; f.write(reinterpret_cast<const char*>(&v), 8); }
        for (const auto* b : {&xtx, &xs, &xty, &ys}) {
            const std::size_t total = b == &xtx ? cap_splits.size() * kD * kD * 4
                                    : b == &xs  ? cap_splits.size() * kD * 4
                                    : b == &xty ? zu(pairs) * kD * kOut * 4
                                                : zu(kLayers) * 2 * kOut * 4;
            std::vector<char> tmp(16u << 20);
            for (std::size_t o = 0; o < total; o += tmp.size()) {
                const std::size_t n = std::min(tmp.size(), total - o);
                CUDA_CHECK(cudaMemcpy(tmp.data(), static_cast<char*>((*b)->p) + o, n, cudaMemcpyDeviceToHost));
                f.write(tmp.data(), static_cast<std::streamsize>(n));
            }
        }
        if (!f) { throw std::runtime_error("ridge: cannot write " + path); }
    }
};

} // namespace ninfer::targets::muse_glimmer
