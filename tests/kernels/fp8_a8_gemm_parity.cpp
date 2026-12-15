// tests/kernels/fp8_a8_gemm_parity.cpp - the row-scaled E4M3 W8A8 product (fp8_gemm.hpp, fp8_a8_gemm_f32 / _bf16), GPU,
// synthetic (no model):
//
//   1. against a double-precision product of the same codes and scales: the codes' products are exact and the kernels
//      sum them in FP32, then stage the scaled tile as BF16 (fp8_finish_mma_tile), so the FP32 output too is a BF16
//      value: within half a BF16 step of the double value plus the FP32 sums' error;
//   2. a token's outputs are bitwise the same whatever the launch's token count: the thin, mid and bulk tiles (up to 32,
//      up to 256 and more tokens; thin for every count when the rows are not a multiple of 128) give a token the same
//      bits, and the BF16 store is the FP32 value rounded to nearest even.
//
//     build/fp8_a8_gemm_parity
#include "basalt/kernels/fp8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;

namespace {
#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}
double e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return s ? -v : v;
}
// any finite code (no NaN: 0x7f / 0xff), subnormals and zero included
uint8_t code(std::mt19937& rng) {
    uint8_t c;
    do c = (uint8_t) rng(); while ((c & 0x7f) == 0x7f);
    return c;
}
template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no CUDA device\n"); return 77; }
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> ud(0.5f, 2.0f);
    constexpr int TMAX = 600;
    double dec[256];
    for (int c = 0; c < 256; ++c) dec[c] = e4m3((uint8_t) c);
    int bad = 0;
    for (const auto& shape : {std::pair<int, int>{256, 4096}, {192, 2048}}) {
        const int rows = shape.first, k = shape.second;
        std::vector<uint8_t> x((size_t) TMAX * k), w((size_t) rows * k);
        std::vector<float> xs(TMAX);
        std::vector<uint16_t> ws(rows);
        for (auto& c : x) c = code(rng);
        for (auto& c : w) c = code(rng);
        for (auto& s : xs) s = 0.01f * ud(rng);
        for (auto& s : ws) s = bf16(0.02f * ud(rng));
        uint8_t *dx = up(x), *dw = up(w);
        float* dxs = up(xs);
        uint16_t* dws = up(ws);
        float* dy = nullptr;
        uint16_t* dyb = nullptr;
        CK(cudaMalloc(&dy, (size_t) TMAX * rows * 4));
        CK(cudaMalloc(&dyb, (size_t) TMAX * rows * 2));
        // tokens [t0, t0 + T) as one launch
        const auto run = [&](int t0, int T) {
            K::Fp8A8Gemm g;
            g.x = dx + (size_t) t0 * k;
            g.x_scales = dxs + t0;
            g.w = dw;
            g.w_scales = dws;
            g.rows = rows;
            g.k = k;
            g.tokens = T;
            K::fp8_a8_gemm_f32(g, dy + (size_t) t0 * rows, nullptr);
            K::fp8_a8_gemm_bf16(g, dyb + (size_t) t0 * rows, nullptr);
            CK(cudaGetLastError());
        };
        // every token in the widest launch (bulk tiles where the rows allow), then the reference against double
        run(0, TMAX);
        CK(cudaDeviceSynchronize());
        std::vector<float> ref((size_t) TMAX * rows);
        std::vector<uint16_t> refb((size_t) TMAX * rows);
        CK(cudaMemcpy(ref.data(), dy, ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(refb.data(), dyb, refb.size() * 2, cudaMemcpyDeviceToHost));
        // a value's error in units of its bound: half a BF16 step (at most 2^-8 of it) plus 2^-20 of the products' absolute sum
        double worst = 0, worst_ref = 0;
        int worst_t = 0, worst_r = 0;
        long bfbad = 0, nonbf = 0;
        for (int t = 0; t < TMAX; t += 7)
            for (int r = 0; r < rows; ++r) {
                double s = 0, a = 0;
                for (int i = 0; i < k; ++i) {
                    const double p = dec[x[(size_t) t * k + i]] * dec[w[(size_t) r * k + i]];
                    s += p;
                    a += std::fabs(p);
                }
                const double sc = (double) xs[t] * (double) f32(ws[r]);
                s *= sc;
                const double e = std::fabs(s - ref[(size_t) t * rows + r]) / (std::ldexp(std::fabs(s), -8) + std::ldexp(a * sc, -20));
                if (e > worst) { worst = e; worst_t = t; worst_r = r; worst_ref = s; }
            }
        for (size_t i = 0; i < ref.size(); ++i) {
            bfbad += refb[i] != bf16(ref[i]);
            nonbf += f32(bf16(ref[i])) != ref[i];
        }
        const bool ok = worst <= 1.0 && bfbad == 0 && nonbf == 0;
        bad += !ok;
        std::printf("%s rows %d k %d, %d tokens: against double, the worst value at %.2f of its bound (token %d row %d: double "
                    "%.9g, kernel %.9g); %ld FP32 values are not BF16 values, the BF16 store %ld differ\n", ok ? "ok  " : "FAIL",
                    rows, k, TMAX, worst, worst_t, worst_r, worst_ref, (double) ref[(size_t) worst_t * rows + worst_r], nonbf,
                    bfbad);
        // the same tokens in narrower launches, at the start and at the end of the range
        for (const int T : {1, 5, 32, 33, 100, 256, 257}) {
            for (const int t0 : {0, TMAX - T}) {
                CK(cudaMemset(dy, 0xff, (size_t) TMAX * rows * 4));
                CK(cudaMemset(dyb, 0xff, (size_t) TMAX * rows * 2));
                run(t0, T);
                CK(cudaDeviceSynchronize());
                std::vector<float> got((size_t) T * rows);
                std::vector<uint16_t> gotb((size_t) T * rows);
                CK(cudaMemcpy(got.data(), dy + (size_t) t0 * rows, got.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(gotb.data(), dyb + (size_t) t0 * rows, gotb.size() * 2, cudaMemcpyDeviceToHost));
                const bool same = std::memcmp(got.data(), ref.data() + (size_t) t0 * rows, got.size() * 4) == 0 &&
                                  std::memcmp(gotb.data(), refb.data() + (size_t) t0 * rows, gotb.size() * 2) == 0;
                bad += !same;
                std::printf("%s rows %d k %d: %3d tokens at %3d bitwise as in the %d-token launch\n", same ? "ok  " : "FAIL",
                            rows, k, T, t0, TMAX);
            }
        }
        CK(cudaFree(dx)); CK(cudaFree(dw)); CK(cudaFree(dxs)); CK(cudaFree(dws)); CK(cudaFree(dy)); CK(cudaFree(dyb));
    }
    std::printf(bad ? "fp8_a8_gemm_parity: FAILED\n" : "fp8_a8_gemm_parity: all passed\n");
    return bad ? 1 : 0;
}
