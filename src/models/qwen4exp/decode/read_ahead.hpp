// src/models/qwen4exp/decode/read_ahead.hpp - which routed ids the CPU tier's file read-ahead asks for.
#pragma once

#include <cstdint>

namespace basalt::core {

/// The distinct nonnegative ids among `n` routed entries whose kind is below 0, in routing order and at most
/// `cap`: the entries the CPU computes, whatever a GPU holds.
inline int64_t read_ahead_ids(const int32_t* ids, const int32_t* kind, int64_t n, int32_t* want, int64_t cap) {
    int64_t m = 0;
    for (int64_t i = 0; i < n && m < cap; ++i)
        if (kind[i] < 0 && ids[i] >= 0) {
            bool seen = false;
            for (int64_t j = 0; j < m && !seen; ++j) seen = want[j] == ids[i];
            if (!seen) want[m++] = ids[i];
        }
    return m;
}

}  // namespace basalt::core
