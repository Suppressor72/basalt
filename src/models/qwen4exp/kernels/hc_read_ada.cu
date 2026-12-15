// src/kernels/cuda/hc_read_ada.cu - see include/basalt/kernels/hc_read_ada.hpp.
//
// One persistent kernel, one CTA of 512 threads per SM, with hc8_gr.cu's arithmetic and reduction tree.  hc8_down gives a
// stream's columns to eight warps: lane l of warp w takes the 4-column slices 32 w + l + 256 m and adds their dot products
// (unscaled by rs) in turn, the warp's butterfly sums its lanes, the eight warps' sums are added in order, and the streams'
// sums are scaled by their rs and added; rs comes from sums of squares formed the same way.  A (stream, warp) pair's columns
// are a class: a CTA serves one class, staging its part of w_norm and of every token's R and bo into shared memory once,
// and each of its warps takes groups of rows over them on hc8_down's lanes, so the butterfly runs inside the warp.  An SM
// reads a small slice of those arrays, however many rows it serves.  The classes' sums meet in global memory, where lanes
// of the other 256 threads add them in hc8_down's order.
//
// R keeps its old value until every CTA is done reading it: each reader forms R' itself, and a CTA writes its columns' R'
// after the barrier.  Hand-offs are words tagged with the read's number, usable the moment they land, and one grid barrier
// before the up phase.  Up takes a contiguous run of columns per CTA, with its weights and the epilogues' inputs staged
// from the start: hc8_up's warp per output column, then the epilogues, a lane per (column, token), from shared memory.
//
// The kernel needs every CTA resident.  Built without fast math, like hc8_gr.cu.
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/hc_read_ada.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, G8 = 32;
constexpr int MT = kFusedGrMaxT;
constexpr int kThreads = 512, kGroup = kThreads / 2, kGroupWarps = kGroup / 32;
constexpr int kDownWarps = 8;                 // hc8_down's warps per stream
constexpr int kSlices = N / 4;                // a stream's 4-column slices
constexpr int kRuns = (kSlices + kDownWarps * 32 - 1) / (kDownWarps * 32);   // slices a lane of hc8_down takes, at most
constexpr int kClasses = HC * kDownWarps;
constexpr int kPlaneF4 = kRuns * 32;          // float4 of a class per array in shared memory: [run][lane]
constexpr int kUnitRows = 4;                  // rows a warp takes at once
constexpr int kUpChunks = HC * LR / 16;       // a column's rows of up in chunks of 16 codes
constexpr int kUpPasses = (kUpChunks + 31) / 32;
constexpr int kUpQF4 = LR / 16;               // a row of up's codes in float4
constexpr int kUpSF4 = 2;                     // a row of up's scales in float4
constexpr int kUpColF4 = HC * (kUpQF4 + kUpSF4);
constexpr int kSmemMin = 50 * 1024;           // two CTAs do not fit one SM
constexpr int kSmemMax = 98 * 1024;
constexpr unsigned long long kWaitNs = 200000000ull;   // a wait's bound
// lo goes over the tile: (2 T + 1) planes hold T rows of it
static_assert(kSlices % 32 == 0 && kUnitRows * MT <= 32 && 2 * kPlaneF4 * 4 >= LR && (LR + HC) % kUnitRows == 0 &&
                  LR % kUnitRows == 0 && LR % 16 == 0, "class geometry");

struct HcAdaArgs {
    const float* R[MT];
    float* R_out[MT];
    const float* bo[MT];
    const float* inj_prev[MT];
    float* lo[MT];
    float* rs[MT];
    float* inj_out[MT];
    float* mixed[MT];
    const float* w_norm;
    const int8_t* qd;
    const uint16_t* sd;
    const int8_t* qu;
    const uint16_t* su;
    const int8_t* qi;
    const uint16_t* si;
    int sd_row, su_row, si_row;
    int nrows;                 // down rows + inject rows
    bool apply;
    bool stage_up;             // up's weights in shared memory
    float eps;
    unsigned long long* red;   // [T * nrows][kClasses] the subtrees' sums, tagged
    unsigned long long* sq64;  // [T][kClasses] the classes' sums of squares, tagged
    unsigned long long* ctr;   // grid barrier arrivals; a read starts at a multiple of the grid
    unsigned long long* word;
    unsigned long long* stamps;
};

// float4 chunks that hold a CTA's run of output columns, at most
__host__ __device__ __forceinline__ int up_chunks_max(int G) { return ((N + G - 1) / G + 3 + 3) >> 2; }

struct BarGroup {   // the barrier of one 256-thread group (ids 1, 2; __syncthreads is 0)
    int id;
    __device__ __forceinline__ void operator()() const { asm volatile("bar.sync %0, 256;" ::"r"(id) : "memory"); }
};

__device__ __forceinline__ float s8(uint32_t w, int j) { return (float) (int) (int8_t) (w >> (8 * j)); }
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t u4_at(const uint4& a, int i) { return i == 0 ? a.x : i == 1 ? a.y : i == 2 ? a.z : a.w; }
__device__ __forceinline__ float f4_at(const float4& a, int i) { return i == 0 ? a.x : i == 1 ? a.y : i == 2 ? a.z : a.w; }
__device__ __forceinline__ unsigned long long now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ unsigned long long ld64_acquire(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
// a load past the L1 with no fence: a tagged word needs no ordering
__device__ __forceinline__ unsigned long long ld64_fresh(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned long long tagged(unsigned tag, float v) {
    return ((unsigned long long) tag << 32) | __float_as_uint(v);
}
static __device__ __noinline__ unsigned long long tag_wait(const unsigned long long* a, unsigned tag, unsigned long long* word, int line) {
    const unsigned long long t0 = now();
    for (;;) {
        const unsigned long long x = ld64_fresh(a);
        if ((unsigned) (x >> 32) == tag) return x;
        const unsigned long long e = now() - t0;
        if (e > kWaitPollNs &&
            wait_give_up(word, e, kWaitNs, wait_abort_code_of(kWaitHcRead, 3, (unsigned) line, blockIdx.x)))
            return x;
    }
}
// K tagged words into x, all loads in flight together; a word still missing is waited for alone
template <int K>
__device__ __forceinline__ void load_tagged(const unsigned long long* a, unsigned tag, unsigned long long* word, int line,
                                            unsigned long long (&x)[K]) {
    for (;;) {
        int miss = -1;
#pragma unroll
        for (int i = 0; i < K; ++i) x[i] = ld64_fresh(a + i);
#pragma unroll
        for (int i = 0; i < K; ++i)
            if ((unsigned) (x[i] >> 32) != tag) miss = i;
        if (miss < 0) return;
        if ((unsigned) (tag_wait(a + miss, tag, word, line) >> 32) != tag) return;
    }
}

__host__ __device__ constexpr int pow2_at_least(int x) { return x <= 1 ? 1 : 2 * pow2_at_least((x + 1) / 2); }
__host__ __device__ constexpr int log2_of(int p) { return p <= 1 ? 0 : 1 + log2_of(p / 2); }
// hc8_gr.cu's reduce-scatter: lane l ends with the total of value index (l >> (5 - log2 P)), each total the same tree as
// the full butterfly (pairs at lane distance 16, 8, 4, 2, 1, and a + b is b + a).  One template level per halving, so
// every index is a constant and the values stay in registers.
template <int P, int M>
struct ScatterLevel {
    static __device__ __forceinline__ void run(float (&v)[P], int lane) {
        constexpr int o = 16 >> log2_of(P / M);
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < M / 2; ++i) {
            const float send = upper ? v[i] : v[i + M / 2];
            const float keep = upper ? v[i + M / 2] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
        ScatterLevel<P, M / 2>::run(v, lane);
    }
};
template <int P>
struct ScatterLevel<P, 1> {
    static __device__ __forceinline__ void run(float (&)[P], int) {}
};
template <int P>
__device__ __forceinline__ float warp_reduce_scatter(float (&v)[P], int lane) {
    static_assert(P >= 1 && P <= 32 && (P & (P - 1)) == 0, "a power of two up to 32");
    ScatterLevel<P, P>::run(v, lane);
    float x = v[0];
#pragma unroll
    for (int o = 16 >> log2_of(P); o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
// the slices a lane of hc8_down's warp w takes
__host__ __device__ constexpr int runs_of(int w) { return (kSlices - 32 * w + kDownWarps * 32 - 1) / (kDownWarps * 32); }

// hc8_down's warp of class cls over rows kUnitRows * u ..: lane l takes the slices 32 w + l + 256 m of stream c, forms each
// slice's dot products as hc8_down does and adds them in turn, then the warp's butterfly.  tile: the class, [plane][run]
// [lane] float4 (plane 0 w_norm, plane 1 + t token t's R').
template <int T>
__device__ __forceinline__ void down_rows(const HcAdaArgs& p, int u, int cls, int lane, const float4* tile, unsigned tag) {
    const int c = cls / kDownWarps, w = cls % kDownWarps, nm = runs_of(w);
    const int8_t* q[kUnitRows];
    const uint16_t* s[kUnitRows];
#pragma unroll
    for (int r = 0; r < kUnitRows; ++r) {
        const int k = min(u * kUnitRows + r, p.nrows - 1);
        if (k < LR) { q[r] = p.qd + (size_t) k * D; s[r] = p.sd + (size_t) k * p.sd_row; }
        else { q[r] = p.qi + (size_t) (k - LR) * D; s[r] = p.si + (size_t) (k - LR) * p.si_row; }
    }
    // every slice's weights first: their loads are in flight together
    uint32_t code[kRuns][kUnitRows];
    uint16_t sh[kRuns][kUnitRows];
#pragma unroll
    for (int m = 0; m < kRuns; ++m) {
        const int col0 = c * N + 4 * (32 * w + kDownWarps * 32 * m + lane);
#pragma unroll
        for (int r = 0; r < kUnitRows; ++r) {
            code[m][r] = m < nm ? *reinterpret_cast<const uint32_t*>(q[r] + col0) : 0u;
            sh[m][r] = m < nm ? s[r][col0 / G8] : (uint16_t) 0;
        }
    }
    float acc[kUnitRows][T];
#pragma unroll
    for (int r = 0; r < kUnitRows; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
#pragma unroll
    for (int m = 0; m < kRuns; ++m) {
        if (m < nm) {
            const float4 wn = tile[m * 32 + lane];
            float wq[kUnitRows][4];
#pragma unroll
            for (int r = 0; r < kUnitRows; ++r) {
                const uint32_t x = code[m][r];
                const float sc = f16f(sh[m][r]);
                wq[r][0] = s8(x, 0) * wn.x * sc; wq[r][1] = s8(x, 1) * wn.y * sc;
                wq[r][2] = s8(x, 2) * wn.z * sc; wq[r][3] = s8(x, 3) * wn.w * sc;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 v = tile[(t + 1) * kPlaneF4 + m * 32 + lane];
#pragma unroll
                for (int r = 0; r < kUnitRows; ++r) {
                    float d = wq[r][0] * v.x;
                    d = fmaf(wq[r][1], v.y, d); d = fmaf(wq[r][2], v.z, d); d = fmaf(wq[r][3], v.w, d);
                    acc[r][t] += d;
                }
            }
        }
    }
    constexpr int P = pow2_at_least(kUnitRows * T), S = 5 - log2_of(P);
    float v[P];   // value r * T + t
#pragma unroll
    for (int i = 0; i < P; ++i) v[i] = i < kUnitRows * T ? acc[i / T][i % T] : 0.0f;
    const float tot = warp_reduce_scatter<P>(v, lane);
    const int i = lane >> S, k = u * kUnitRows + i / T;
    if ((lane & ((1 << S) - 1)) == 0 && i < kUnitRows * T && k < p.nrows)
        p.red[((size_t) (i % T) * p.nrows + k) * kClasses + cls] = tagged(tag, tot);
}

// the class's sums of squares, as hc8_down forms them beside its dot products
template <int T>
__device__ __forceinline__ void down_sq(const HcAdaArgs& p, int cls, int lane, const float4* tile, unsigned tag) {
    const int nm = runs_of(cls % kDownWarps);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int m = 0; m < kRuns; ++m) {
        if (m < nm) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 v = tile[(t + 1) * kPlaneF4 + m * 32 + lane];
                float sq = v.x * v.x;
                sq = fmaf(v.y, v.y, sq); sq = fmaf(v.z, v.z, sq); sq = fmaf(v.w, v.w, sq);
                acc[t] += sq;
            }
        }
    }
    constexpr int P = pow2_at_least(T), S = 5 - log2_of(P);
    float v[P];
#pragma unroll
    for (int i = 0; i < P; ++i) v[i] = i < T ? acc[i] : 0.0f;
    const float tot = warp_reduce_scatter<P>(v, lane);
    const int i = lane >> S;
    if ((lane & ((1 << S) - 1)) == 0 && i < T) p.sq64[(size_t) i * kClasses + cls] = tagged(tag, tot);
}

// hc8_up's warp for output column d (the CTA's k-th): the column's rows as 16-code chunks over the lanes, each chunk's lo
// values read in the lane's rotated order, up to the butterfly's sums, which go to spart [k][T] float4 by stream.
// slo: [T][LR] in shared memory; sq / ss: the staged codes [k][HC][LR] and scales [k][HC][2 float4]
template <int T>
__device__ __forceinline__ void up_column(const HcAdaArgs& p, int k, int d, int lane, const float* slo, float* spart,
                                          const int8_t* sq, const uint16_t* ss) {
    constexpr int U = LR / 16;
    // the weights of the column's chunks first: their loads are in flight together
    uint4 wv[kUpPasses];
    float sc[kUpPasses];
#pragma unroll
    for (int j = 0; j < kUpPasses; ++j) {
        const int idx = lane + 32 * j;
        if (idx < kUpChunks) {
            const int c = idx / U, kk = idx - c * U;
            if (p.stage_up) {
                wv[j] = *reinterpret_cast<const uint4*>(sq + (size_t) (k * HC + c) * LR + 16 * kk);
                sc[j] = f16f(ss[(k * HC + c) * (kUpSF4 * 8) + (16 * kk) / G8]);
            } else {
                const size_t row = (size_t) c * N + d;
                wv[j] = reinterpret_cast<const uint4*>(p.qu + row * LR)[kk];
                sc[j] = f16f(p.su[row * p.su_row + (16 * kk) / G8]);
            }
        }
    }
    constexpr int P = pow2_at_least(HC * T);
    float part[P];   // value c * T + t
#pragma unroll
    for (int i = 0; i < P; ++i) part[i] = 0.0f;
#pragma unroll
    for (int j = 0; j < kUpPasses; ++j) {
        const int idx = lane + 32 * j;
        if (idx < kUpChunks) {
            const int c = idx / U, kk = idx - c * U;
            float qf[16];   // in the lane's rotated order
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const uint32_t ww = u4_at(wv[j], (jj + lane) & 3);
#pragma unroll
                for (int bb = 0; bb < 4; ++bb) qf[4 * jj + bb] = s8(ww, bb);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float* lt = slo + t * LR + 16 * kk;
                float v = 0.0f;
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const float4 l = *reinterpret_cast<const float4*>(lt + 4 * ((jj + lane) & 3));
                    v = fmaf(qf[4 * jj], l.x, v);
                    v = fmaf(qf[4 * jj + 1], l.y, v);
                    v = fmaf(qf[4 * jj + 2], l.z, v);
                    v = fmaf(qf[4 * jj + 3], l.w, v);
                }
#pragma unroll
                for (int cc = 0; cc < HC; ++cc)
                    if (cc == c) part[cc * T + t] = fmaf(sc[j], v, part[cc * T + t]);
            }
        }
    }
    constexpr int S = 5 - log2_of(P);
    const float tot = warp_reduce_scatter<P>(part, lane);
    const int i = lane >> S;
    if ((lane & ((1 << S) - 1)) == 0 && i < HC * T) spart[(k * T + i % T) * HC + i / T] = tot;
}

template <int T>
__global__ void __launch_bounds__(kThreads, 1) k_hc_ada(const __grid_constant__ HcAdaArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) float4 sm[];
    __shared__ float srs[T * HC];
    __shared__ float sw[T * HC];
    __shared__ unsigned stag[2];
    const int tid = threadIdx.x, b = blockIdx.x, G = gridDim.x, lane = tid & 31;
    // the CTA's run of output columns, its float4 chunks of the arrays' columns
    const int d0 = b * N / G, d1 = (b + 1) * N / G, ncol = d1 - d0, a0 = d0 & ~3, nf4 = (d1 - a0 + 3) >> 2;
    const int ncol_max = (N + G - 1) / G, nf4_max = up_chunks_max(G);
    const int planes = p.apply ? 2 * T + 1 : T + 1;
    float4* s_up = sm + (2 * T + 1) * kPlaneF4;
    int8_t* sq = reinterpret_cast<int8_t*>(s_up);
    uint16_t* ss = reinterpret_cast<uint16_t*>(sq + (size_t) ncol_max * HC * LR);
    float* spart = reinterpret_cast<float*>(s_up + (p.stage_up ? ncol_max * kUpColF4 : 0));
    float4* sx = reinterpret_cast<float4*>(spart) + ncol_max * T;   // [T][HC][nf4] R', then [HC][nf4] w_norm, [T][nf4] bo
    float4* sn = sx + T * HC * nf4_max;
    float4* sb = sn + HC * nf4_max;
    const BarGroup gsync{1 + (tid >> 8)};
    auto mark = [&](int i) {
        if (p.stamps != nullptr && tid == 0) {
            __threadfence();
            p.stamps[(size_t) b * kHcAdaStamps + i] = now();
        }
    };
    mark(0);
    if (tid < kGroup) {
        // ======== the class's columns into shared memory: w_norm, R, and bo when R' is to be formed
        const int cls = b % kClasses, c = cls / kDownWarps, w = cls % kDownWarps, per = runs_of(w) * 32;
        if (tid == 0) stag[0] = (unsigned) (ld64_acquire(p.ctr) / G + 1);
        if (p.apply && tid < T * HC) sw[tid] = 2.0f / (1.0f + expf(-p.inj_prev[tid / HC][tid % HC] / (float) HC));
        for (int i = tid; i < planes * per; i += kGroup) {
            const int pl = i / per, off = i - pl * per;
            const int cn = 4 * (32 * w + kDownWarps * 32 * (off >> 5) + (off & 31)), col = c * N + cn;
            const float* src = pl == 0 ? p.w_norm + col : pl <= T ? p.R[pl - 1] + col : p.bo[pl - T - 1] + cn;
            cp_async16(sm + pl * kPlaneF4 + off, src);
        }
        cp_async_commit();
        cp_async_wait();
        gsync();
        mark(1);
        // ======== R' in shared memory
        if (p.apply) {
            for (int i = tid; i < T * per; i += kGroup) {
                const int t = i / per, off = i - t * per;
                const float wc = sw[t * HC + c];
                float4 x = sm[(t + 1) * kPlaneF4 + off];
                const float4 bv = sm[(T + 1 + t) * kPlaneF4 + off];
                x.x = fmaf(bv.x, wc, x.x); x.y = fmaf(bv.y, wc, x.y); x.z = fmaf(bv.z, wc, x.z); x.w = fmaf(bv.w, wc, x.w);
                sm[(t + 1) * kPlaneF4 + off] = x;
            }
            gsync();
        }
        mark(2);
        // ======== down: unit 0 the class's sums of squares (rs needs them first), then kUnitRows rows a unit
        {
            const int ci = b / kClasses, nc = (G - 1 - cls) / kClasses + 1, nu = p.nrows / kUnitRows + 1;
            const unsigned tag = stag[0];
            for (int u = (tid >> 5) * nc + ci; u < nu; u += kGroupWarps * nc) {
                if (u == 0) down_sq<T>(p, cls, lane, sm, tag);
                else down_rows<T>(p, u - 1, cls, lane, sm, tag);
            }
        }
        mark(3);
    } else {
        const int ti = tid - kGroup;
        if (ti == 0) stag[1] = (unsigned) (ld64_acquire(p.ctr) / G + 1);
        // ======== the columns of up's epilogues into shared memory
        {
            const int nx = T * HC * nf4, nn = HC * nf4, nb = p.apply ? T * nf4 : 0;
            for (int i = ti; i < nx + nn + nb; i += kGroup) {
                if (i < nx) {
                    const int t = i / (HC * nf4), rest = i - t * (HC * nf4), c = rest / nf4, f = rest - c * nf4;
                    cp_async16(sx + (size_t) (t * HC + c) * nf4_max + f, p.R[t] + (size_t) c * N + a0 + 4 * f);
                } else if (i < nx + nn) {
                    const int c = (i - nx) / nf4, f = i - nx - c * nf4;
                    cp_async16(sn + c * nf4_max + f, p.w_norm + (size_t) c * N + a0 + 4 * f);
                } else {
                    const int t = (i - nx - nn) / nf4, f = i - nx - nn - t * nf4;
                    cp_async16(sb + t * nf4_max + f, p.bo[t] + a0 + 4 * f);
                }
            }
            cp_async_commit();
        }
        // ======== up's weights on their way
        if (p.stage_up) {
            for (int i = ti; i < ncol * kUpColF4; i += kGroup) {
                const int k = i / kUpColF4, rest = i - k * kUpColF4;
                const int c = rest / (kUpQF4 + kUpSF4), x = rest - c * (kUpQF4 + kUpSF4);
                const size_t row = (size_t) c * N + d0 + k;
                if (x < kUpQF4) cp_async16(sq + (size_t) (k * HC + c) * LR + x * 16, p.qu + row * LR + x * 16);
                else cp_async16(ss + (size_t) (k * HC + c) * (kUpSF4 * 8) + (x - kUpQF4) * 8, p.su + row * p.su_row + (x - kUpQF4) * 8);
            }
            cp_async_commit();
        }
        gsync();
        const unsigned tag = stag[1];
        // ======== rs from the classes' sums of squares, a stream's warps in hc8_down's order
        if (ti < T * HC) {
            const int t = ti / HC, c = ti - t * HC;
            unsigned long long x[kDownWarps];
            load_tagged<kDownWarps>(p.sq64 + (size_t) t * kClasses + c * kDownWarps, tag, p.word, __LINE__, x);
            float s2 = 0.0f;
#pragma unroll
            for (int w = 0; w < kDownWarps; ++w) s2 += __uint_as_float((unsigned) x[w]);
            const float rs = rsqrtf(s2 / (float) N + p.eps);
            srs[ti] = rs;
            if (b == 0) p.rs[t][c] = rs;
        }
        gsync();
        // ======== a row's sums in hc8_down's order, a lane per (token, row)
        for (int k = ti * G + b; k < T * p.nrows; k += kGroup * G) {
            const int t = k / p.nrows, row = k - t * p.nrows;
            unsigned long long x[kClasses];
            load_tagged<kClasses>(p.red + (size_t) k * kClasses, tag, p.word, __LINE__, x);
            float v = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float s2 = 0.0f;
#pragma unroll
                for (int w = 0; w < kDownWarps; ++w) s2 += __uint_as_float((unsigned) x[c * kDownWarps + w]);
                v = fmaf(srs[t * HC + c], s2, v);
            }
            if (row < LR) {
                const float xv = v / (float) HC;
                p.lo[t][row] = xv / (1.0f + expf(-xv));
            } else {
                p.inj_out[t][row - LR] = v;
            }
        }
        if (ti * G + b < T * p.nrows || (b == 0 && ti < T * HC)) __threadfence();
        cp_async_wait();
    }
    __syncthreads();
    mark(4);
    // ======== every CTA's lo is written, and every CTA is done reading R
    if (tid == 0) {
        const unsigned long long old = atomicAdd(p.ctr, 1ull);
        const unsigned long long target = (old / G + 1) * G;
        const unsigned long long t0 = now();
        while (ld64_acquire(p.ctr) < target) {
            __nanosleep(32);
            const unsigned long long e = now() - t0;
            if (e > kWaitPollNs &&
                wait_give_up(p.word, e, kWaitNs, wait_abort_code_of(kWaitHcRead, 2, (unsigned) __LINE__, blockIdx.x)))
                break;
        }
    }
    __syncthreads();
    mark(5);
    // ======== lo into shared memory; R' of the CTA's columns, in shared memory and out to R_out
    float* slo = reinterpret_cast<float*>(sm);
    for (int i = tid; i < T * LR; i += kThreads) slo[i] = p.lo[i / LR][i % LR];
    if (p.apply) {
        for (int i = tid; i < T * HC * nf4; i += kThreads) {
            const int t = i / (HC * nf4), rest = i - t * (HC * nf4), c = rest / nf4, f = rest - c * nf4;
            const int ic = (t * HC + c) * nf4_max + f, col = a0 + 4 * f;
            const float wc = sw[t * HC + c];
            float4 x = sx[ic];
            const float4 bv = sb[t * nf4_max + f];
            x.x = fmaf(bv.x, wc, x.x); x.y = fmaf(bv.y, wc, x.y); x.z = fmaf(bv.z, wc, x.z); x.w = fmaf(bv.w, wc, x.w);
            sx[ic] = x;
            float* out = p.R_out[t] + (size_t) c * N + col;
            if (col >= d0 && col + 4 <= d1) {
                *reinterpret_cast<float4*>(out) = x;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (col + j >= d0 && col + j < d1) out[j] = f4_at(x, j);
            }
        }
    }
    __syncthreads();
    mark(6);
    // ======== up: a warp per output column, then the epilogues, a lane per (column, token)
    for (int k = tid >> 5; k < ncol; k += kThreads / 32) up_column<T>(p, k, d0 + k, lane, slo, spart, sq, ss);
    __syncthreads();
    mark(7);
    const float* sxf = reinterpret_cast<const float*>(sx);
    const float* snf = reinterpret_cast<const float*>(sn);
    for (int i = tid; i < ncol * T; i += kThreads) {
        const int t = i % T, k = i / T, e = d0 + k - a0;
        const float4 pc = reinterpret_cast<const float4*>(spart)[k * T + t];
        float m = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float xn = sxf[(size_t) (t * HC + c) * nf4_max * 4 + e] * snf[(size_t) c * nf4_max * 4 + e] * srs[t * HC + c];
            m = fmaf(xn, 1.0f / (1.0f + expf(-f4_at(pc, c))), m);
        }
        p.mixed[t][d0 + k] = m / (float) HC;
    }
    mark(8);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

using HFn = void (*)(HcAdaArgs);
HFn ada_kernel(int T) {
    switch (T) {
        case 1: return k_hc_ada<1>;
        case 2: return k_hc_ada<2>;
        case 3: return k_hc_ada<3>;
        case 4: return k_hc_ada<4>;
        case 5: return k_hc_ada<5>;
        case 6: return k_hc_ada<6>;
        case 7: return k_hc_ada<7>;
        default: return k_hc_ada<8>;
    }
}
// the shared memory a launch takes: the tile, up's staged weights when they fit, up's dots, the epilogues' columns
int ada_smem_base(int T, int G) {
    const int nf = up_chunks_max(G);
    return (2 * T + 1) * kPlaneF4 * 16 + ((N + G - 1) / G * T + T * HC * nf + HC * nf + T * nf) * 16;
}
bool ada_stage_up(int T, int G) { return ada_smem_base(T, G) + (N + G - 1) / G * kUpColF4 * 16 <= kSmemMax; }
int ada_smem(int T, int G) {
    const int need = ada_smem_base(T, G) + (ada_stage_up(T, G) ? (N + G - 1) / G * kUpColF4 * 16 : 0);
    return need > kSmemMin ? need : kSmemMin;
}

struct AdaDev {
    bool checked = false, ok = false, ada = false;
    int ctas = 0;
    unsigned long long *ctr = nullptr, *red = nullptr, *sq64 = nullptr;
};
AdaDev g_dev[16];
bool g_on = false;
int g_test_grid = 0;
unsigned long long* g_test_stamps = nullptr;

AdaDev& ada_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    static AdaDev none;
    if (dev < 0 || dev >= 16) return none;
    AdaDev& d = g_dev[dev];
    if (!d.checked) {
        d.checked = true;
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        d.ada = major == 8 && minor == 9;
    }
    return d;
}

bool al(const void* p, uintptr_t m) { return p != nullptr && ((uintptr_t) p & (m - 1)) == 0; }
int grid_of(const AdaDev& d) { return g_test_grid > 0 ? g_test_grid : d.ctas; }

}  // namespace

void hc_read_ada_enable(bool on) { g_on = on; }

void hc_read_ada_test_grid(int ctas) {
    g_test_grid = ctas;
    AdaDev& d = ada_dev();   // the barrier's count is a multiple of the grid, and a new count starts the tags again
    cudaMemset(d.ctr, 0, 8);
    cudaMemset(d.sq64, 0, (size_t) MT * kClasses * 8);
    cudaMemset(d.red, 0, (size_t) MT * (LR + HC) * kClasses * 8);
}

void hc_read_ada_test_stamps(unsigned long long* stamps, int ord) {
    g_test_stamps = stamps == nullptr ? nullptr : stamps + (size_t) ord * grid_of(ada_dev()) * kHcAdaStamps;
}

void hc_read_ada_init() {
    AdaDev& d = ada_dev();
    if (!g_on || !d.ada || d.ok) return;
    int dev = 0, sms = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    wait_abort_init();
    bool ok = sms >= kClasses && optin >= kSmemMax + 256 &&
              cudaMalloc((void**) &d.ctr, 8) == cudaSuccess && cudaMemset(d.ctr, 0, 8) == cudaSuccess &&
              cudaMalloc((void**) &d.sq64, (size_t) MT * kClasses * 8) == cudaSuccess &&
              cudaMemset(d.sq64, 0, (size_t) MT * kClasses * 8) == cudaSuccess &&
              cudaMalloc((void**) &d.red, (size_t) MT * (LR + HC) * kClasses * 8) == cudaSuccess &&
              cudaMemset(d.red, 0, (size_t) MT * (LR + HC) * kClasses * 8) == cudaSuccess;
    for (int T = 1; ok && T <= MT; ++T) {
        const HFn f = ada_kernel(T);
        int occ = 0;
        ok = cudaFuncSetAttribute((const void*) f, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemMax) == cudaSuccess &&
             cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, f, kThreads, (size_t) ada_smem(T, sms)) == cudaSuccess && occ >= 1;
    }
    d.ok = ok && cudaGetLastError() == cudaSuccess;
    d.ctas = sms;
    if (!d.ok) {
        basalt::log::error("basalt", "hc_read_ada: FATAL: kernel initialisation failed (%s)", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    basalt::log::info("basalt", "hc read: sm_89 kernel, %d CTAs of %d threads", d.ctas, kThreads);
}

int hc_read_ada_occupancy(int n_tok, int* smem_bytes) {
    int occ = 0;
    const int g = grid_of(ada_dev());
    if (smem_bytes != nullptr) *smem_bytes = ada_smem(n_tok, g);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, ada_kernel(n_tok), kThreads, (size_t) ada_smem(n_tok, g));
    return occ;
}

bool hc_read_ada_supported(const FusedGrArgs* a, int n_tok) {
    const AdaDev& d = ada_dev();
    if (!g_on || !d.ok || a == nullptr || n_tok < 1 || n_tok > MT || grid_of(d) < kClasses) return false;
    Hc8View vd, vu, vi;
    const bool inj = a[0].w_inject != nullptr;
    if (!hc8_view(a[0].w_down, vd) || !hc8_view(a[0].w_up, vu) || (inj && !hc8_view(a[0].w_inject, vi))) return false;
    if (vd.cols != D || vd.rows != LR || vu.rows != D || vu.cols != LR || (inj && (vi.rows != HC || vi.cols != D))) return false;
    if (!al(a[0].w_norm, 16) || !al(vu.q, 16) || !al(vu.s, 16) || vu.srow != kUpSF4 * 8) return false;
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if (!al(x.R, 16) || !x.w_norm || !x.lo || !x.rs || !x.mixed || (inj && !x.inject_out) || x.apply != a[0].apply ||
            (x.apply && (!al(x.bo_prev, 16) || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm)
            return false;
    }
    return true;
}

void hc_read_ada(const FusedGrArgs* a, int n_tok, void* stream) {
    AdaDev& d = ada_dev();
    if (!hc_read_ada_supported(a, n_tok)) {
        basalt::log::error("basalt", "hc_read_ada: unsupported arguments or device");
        std::exit(1);
    }
    Hc8View vd, vu, vi;
    const bool inj = a[0].w_inject != nullptr;
    hc8_view(a[0].w_down, vd);
    hc8_view(a[0].w_up, vu);
    if (inj) hc8_view(a[0].w_inject, vi);
    HcAdaArgs p{};
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        p.R[t] = x.R; p.R_out[t] = x.R_out; p.bo[t] = x.bo_prev; p.inj_prev[t] = x.inj_prev;
        p.lo[t] = x.lo; p.rs[t] = x.rs; p.inj_out[t] = x.inject_out; p.mixed[t] = x.mixed;
    }
    const int g = grid_of(d);
    p.w_norm = a[0].w_norm;
    p.qd = vd.q; p.sd = vd.s; p.sd_row = vd.srow;
    p.qu = vu.q; p.su = vu.s; p.su_row = vu.srow;
    if (inj) { p.qi = vi.q; p.si = vi.s; p.si_row = vi.srow; }
    p.nrows = LR + (inj ? HC : 0);
    p.apply = a[0].apply;
    p.stage_up = ada_stage_up(n_tok, g);
    p.eps = a[0].eps;
    p.red = d.red;
    p.sq64 = d.sq64;
    p.ctr = d.ctr;
    p.word = wait_abort_device_word();
    p.stamps = g_test_stamps;
    ada_kernel(n_tok)<<<g, kThreads, (size_t) ada_smem(n_tok, g), (cudaStream_t) stream>>>(p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc_read_ada: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
