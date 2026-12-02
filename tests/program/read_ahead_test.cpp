// tests/program/read_ahead_test.cpp - which routed ids the CPU tier's file read-ahead asks for (CPU only).
// The read-ahead is queued for the entries the CPU computes, whatever a GPU holds: the plan can hand the CPU an
// entry whose expert a tier holds too (the same id twice in one window, or a tier the device plan does not serve).
// An entry of any other kind runs on a GPU from memory that is already there and asks for nothing.
#include "models/qwen4exp/decode/read_ahead.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::core::read_ahead_ids;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// kind of an entry: -1 the CPU, 0 the main card's cache, 1 staged from host RAM, 2 the first peer, 3 a further peer
bool asks_for(const std::vector<int32_t>& ids, const std::vector<int32_t>& kind, const std::vector<int32_t>& want,
              int64_t cap = 128) {
    int32_t out[128];
    const int64_t m = read_ahead_ids(ids.data(), kind.data(), (int64_t) ids.size(), out, cap);
    return m == (int64_t) want.size() && std::equal(want.begin(), want.end(), out);
}
}  // namespace

int main() {
    check(asks_for({5, 6, 7, 8, 9, 10}, {0, 1, 2, 3, -1, -1}, {9, 10}),
          "only the entries the CPU computes are queued, whatever the other kinds");
    check(asks_for({5, 5}, {2, -1}, {5}), "an id a GPU serves in one entry and the CPU computes in another is queued");
    check(asks_for({5, 6}, {2, -1}, {6}), "the entry the peer serves is not the one queued");
    check(asks_for({5, 5, 5}, {-1, -1, -1}, {5}), "an id the CPU computes for several entries is queued once");
    check(asks_for({7, 2, 5}, {-1, -1, -1}, {7, 2, 5}), "the order is the routing order, not a sorted one");
    check(asks_for({4, 8, 4, 9, 8}, {-1, -1, 0, -1, -1}, {4, 8, 9}),
          "a later entry on a GPU does not take the id off the list");
    check(asks_for({-1, 5, -1}, {-1, -1, -1}, {5}), "a dropped entry queues nothing");
    check(asks_for({}, {}, {}), "no entry, no request");
    check(asks_for({99, 9, 9, 3, 7}, {1, -1, -1, -1, -1}, {9, 3}, 2),
          "the cap counts distinct queued ids, wherever in the window they come");
    check(asks_for({1, 2, 3, 4}, {0, 2, -1, -1}, {3, 4}, 2),
          "the scan goes past the first cap entries to find the CPU's");
    std::vector<int32_t> ids, kind;
    for (int32_t e = 0; e < 200; ++e) { ids.push_back(e); kind.push_back(-1); }
    int32_t out[128];
    const int64_t m = read_ahead_ids(ids.data(), kind.data(), (int64_t) ids.size(), out, 128);
    bool capped = m == 128;
    for (int64_t i = 0; i < m && capped; ++i) capped = out[i] == (int32_t) i;
    check(capped, "no more than the cap, the first ids in routing order");
    if (failures == 0) std::printf("read_ahead_test: all passed\n");
    return failures == 0 ? 0 : 1;
}
