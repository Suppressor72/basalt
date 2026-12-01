// src/models/qwen4exp/serve/expert_residency.hpp - a preservation: the experts whose main-card slots are about to
// go get a copy on an expert tier first.
//
// The elastic KV, a prompt loan and the image encoder each take slots of the main card's expert cache. With no RAM
// copy of the experts a slot may hold its expert's only copy, so the taker gives each a home in a tier's spare slot
// before the slots are its: the tiers in the order of their links, the fastest first. The walk over the tiers is
// here, once; what a taker does with an expert no tier had room for stays with it (RAM homes, the file, a warning,
// a refusal).
// Nothing here touches a device: a taker hands over its tiers through four operations, so a test's model of a tier
// walks the same code as the engine's.
#pragma once

#include "basalt/log.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// How a preservation ended.
enum class Preserve {
    done,    ///< every copy the walk queued is proven complete: the slots are the caller's to take; `want` keeps what no tier had room for
    failed,  ///< a tier could not copy, and what it had queued has been waited for: the slots are intact, the caller decides
    stuck,   ///< a tier's queued copies did not finish, or its wait failed: the runtime cannot be trusted (`untrusted` is set)
};

/// Gives every expert of `want` (residency indices: layer * n_expert + expert) a copy on a tier, and takes each one
/// that found a home out again: what is left, no tier had a spare slot for.  `err` says why on `failed` and `stuck`.
/// A tier publishes nothing when its `land` fails, but the copies it queued may still be reading the main card's
/// slots: the walk waits for them (`drain`, for a bounded time) before it returns, so no caller takes a slot a copy
/// reads - and a copy that does not finish makes the runtime untrusted instead of holding the failure back.
/// `quiet_region`: the caller is at a point where nothing reads a tier (the device is synced) and this is every
/// expert whose main slot it is about to take - `want` and the rest alike, in index order.  A tier whose spares are
/// out may then forget the copies it holds of experts the main card holds again, never one of the region's (its tier
/// copy is about to be all it has: while the walk runs the main card still holds what it lands), and take what fits
/// in the slots that frees.  Without it no tier forgets anything: beside decoding slots, a slot a tier forgets may
/// be one a window still reads.  A region that leaves a wanted expert out is refused, `failed` with `err`.
///
/// The tiers are in their own order, each with `awake()`, `link_gbps`, `land(experts, landed, err)`, `drain(err)` and
/// `forget_copies(protect, want, needed)`.  A `land` reports in `landed` only experts it was given, and holds each
/// once its copies are proven complete.  A `drain` answers 1 (done), 0 (still running at its deadline) or -1 (the
/// wait failed; `err`).
template <class Tier>
Preserve preserve_on_tiers(std::vector<Tier>& tiers, std::vector<int32_t>& want, const std::vector<int32_t>* quiet_region,
                           std::atomic<bool>& untrusted, const char* what, std::string& err) {
    std::sort(want.begin(), want.end());   // each expert once: a second entry would take a second slot for it
    want.erase(std::unique(want.begin(), want.end()), want.end());
    if (quiet_region != nullptr &&
        (quiet_region == &want ||   // the walk takes what it lands out of `want`: as its own protection it would forget
         !std::is_sorted(quiet_region->begin(), quiet_region->end()) ||
         !std::includes(quiet_region->begin(), quiet_region->end(), want.begin(), want.end()))) {
        err = "the quiet region has to name, in index order, every expert whose main slot is taken - the wanted ones too";
        return Preserve::failed;
    }
    std::vector<size_t> order(tiers.size());
    for (size_t k = 0; k < order.size(); ++k) order[k] = k;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return tiers[a].link_gbps > tiers[b].link_gbps; });
    for (const size_t k : order) {
        Tier& t = tiers[k];
        if (!t.awake()) continue;
        size_t took = 0;
        // the second try is behind a forgotten copy: only a caller at a quiet point gets one
        for (int attempt = 0; attempt < (quiet_region != nullptr ? 2 : 1) && !want.empty(); ++attempt) {
            if (attempt == 1 && t.forget_copies(*quiet_region, want, (int64_t) want.size()) == 0)
                break;   // nothing to forget that a remaining expert fits in: the next tier gets its chance
            std::vector<int32_t> landed;
            if (!t.land(want, landed, err)) {
                std::string de;
                const int drained = t.drain(de);
                if (drained != 1) {   // its copies are still reading the main card, or the wait failed
                    err += drained == 0 ? " / its queued copies did not finish in time" : " / " + de;
                    basalt::log::error("basalt serve", "%s: preserving the experts it displaces failed and the tier would not "
                                     "drain: %s", what, err.c_str());
                    untrusted.store(true);
                    return Preserve::stuck;
                }
                return Preserve::failed;
            }
            for (const int32_t x : landed)
                want.erase(std::remove(want.begin(), want.end(), x), want.end());
            took += landed.size();
        }
        if (took > 0)
            basalt::log::info("basalt serve", "%s: tier landed %zu displaced experts D2D from the main card (%zu left after "
                             "this tier)", what, took, want.size());
    }
    return Preserve::done;
}

}  // namespace basalt::models::qwen4exp::serve
