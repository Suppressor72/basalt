#pragma once
// Whether the current device has TMA, thread-block clusters and mbarrier transaction counts (compute capability 9.0+),
// cached per device. Below it the callers run their cp.async kernels.
#include <cuda_runtime.h>

#include <atomic>

namespace basalt::kernels {

inline bool tma_device() {
    static std::atomic<signed char> known[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return true;
    }
    signed char k = known[dev].load(std::memory_order_acquire);
    if (k == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return true;
        }
        k = major >= 9 ? 2 : 1;
        known[dev].store(k, std::memory_order_release);
    }
    return k == 2;
}

}  // namespace basalt::kernels
