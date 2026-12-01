// src/models/qwen4exp/serve/memory.cpp - memory operations for the persistent engine.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_state.hpp"

#include "basalt/core/host_plan.hpp"

namespace basalt::models::qwen4exp::serve {

// the prompt path's loan with `live` slots: its chunk as large as fits, and the first slot it covers
int32_t QfnRuntime::loan_plan(int64_t live, int64_t& chunk) {
    PfPart& p = pf_parts[0];
    auto fits = [&](int64_t c) {
        const int64_t k = part_slots(p, c);
        return k > 0 && k + 128 <= live && !(o.prefill_auto && k * 100 > auto_lend_pct * live);
    };
    // auto: the largest chunk on the start-up's 256-token grid, so a few slots lent away cost a few tokens
    // of chunk, not half of it
    int64_t c = chunk_full;
    if (o.prefill_auto && !fits(c)) {
        c = engine_local::biggest_chunk(chunk_full, fits);
        if (c == 0) c = 256;
    }
    while (c > 256 && !fits(c)) c = std::max<int64_t>(256, c / 2 / 256 * 256);
    chunk = c;
    return (int32_t) std::max<int64_t>(0, live - part_slots(p, c));
}

void QfnRuntime::relend() {   // the prompt path's loan: the end of the slots left, its chunk as large as fits
    if (pf_parts.empty() || pf_parts[0].first < 0) return;
    PfPart& p = pf_parts[0];
    int64_t c = 0;
    p.first = loan_plan(xcache.slots(), c);
    o.prefill_chunk = c;
    p.first_now = -1;   // laid out again at the next loan
}

// The resident RAM mode holds only the experts no slot holds, so an expert in a slot about to go has no RAM
// copy: it is copied from its slot into a RAM home first and read from there like the compact copy's.  Refused
// (nothing copied) when the RAM above the floor cannot take them.  `live`: the slots that stay.
bool QfnRuntime::home_given_up(int64_t live, std::string& e) {
    if (!src.complement_ready()) return true;
    // the slots the loan will overwrite keep a RAM copy too, so a prompt never costs a file read
    int64_t from = live;
    if (!pf_parts.empty() && pf_parts[0].first >= 0) {
        int64_t c = 0;
        from = std::min<int64_t>(live, loan_plan(live, c));
    }
    std::vector<std::pair<int32_t, int32_t>> give;
    std::vector<int32_t> slots;
    for (size_t i = 0; i < host_res.size(); ++i) {
        const int64_t layer = (int64_t) i / g.n_expert, ex = (int64_t) i % g.n_expert;
        if (host_res[i] >= from && !src.has_resident(layer, ex)) {
            give.emplace_back((int32_t) layer, (int32_t) ex);
            slots.push_back(host_res[i]);
        }
    }
    if (give.empty()) return true;
    if (experts_to_homes(give, slots, e) != 1) return false;
    basalt::log::info("basalt serve", "VRAM: %zu experts moved from the cache to RAM (%.0f MiB held)", give.size(),
                 (double) src.homes_bytes() / 1048576.0);
    return true;
}

// Each expert of `give` is copied from its live cache slot `slots[k]` into a RAM home, and reads from there from
// the commit on like the compact copy's.  1: committed.  0: refused, nothing taken (the RAM above the floor cannot
// hold them, a swap is in flight).  -1: a copy or its wait failed; nothing is committed, and the regions go only
// once the device is proven drained - a wait that fails proves nothing, and the engine is marked fatal for it.
int QfnRuntime::experts_to_homes(const std::vector<std::pair<int32_t, int32_t>>& give, const std::vector<int32_t>& slots,
                                 std::string& e) {
    std::vector<uint8_t*> dst;
    if (!src.homes_take(give, e, dst)) return 0;
    const auto fail = [&]() {
        const cudaError_t err = cudaDeviceSynchronize();   // queued copies stop before their regions go
        (void) cudaGetLastError();
        if (err == cudaSuccess) src.homes_abort();
        else {
            basalt::log::error("basalt serve", "waiting for the copies into RAM homes failed (%s): the runtime cannot be "
                             "trusted to serve on", cudaGetErrorString(err));
            fatal = true;
        }
        return -1;
    };
    for (size_t k = 0; k < give.size(); ++k) {
        const size_t bytes = (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(give[k].first);
        if (cudaMemcpyAsync(dst[k], xcache.device_slot(slots[k]), bytes, cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
            e = std::string("copying an expert to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
            return fail();
        }
    }
    const cudaError_t waited = cudaDeviceSynchronize();
    if (waited != cudaSuccess) {
        e = std::string("copying the experts to RAM failed: ") + cudaGetErrorString(waited);
        return fail();
    }
    src.homes_commit();
    return 1;
}

// The experts hold their slots again: their homes are given up and the regions of their loan (from `from` on)
// returned; earlier regions stay.  The bytes returned.
uint64_t QfnRuntime::homes_release(const std::vector<std::pair<int32_t, int32_t>>& experts, uint64_t from) {
    for (const auto& [l, ex] : experts) (void) src.home_release(l, ex);
    return src.homes_reclaim(from);
}

// `for_sleep` (SLEEP and WAKE): the cache goes to its smallest size and comes back to the same placement, with no
// request between the two, so neither --vram-elastic (any segmented cache does) nor a peer card's tier stands in
// the way
bool QfnRuntime::vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply) {
    // `VRAM` alone: the reserve the engine started with (--vram-reserve-mib)
    char* end = nullptr;
    const bool bare = cmd.find_first_not_of(' ', 4) == std::string::npos;
    const long long reserve = bare ? (long long) o.vram_reserve_mib : std::strtoll(cmd.c_str() + 4, &end, 10);
    if (!bare && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
    if (reserve < vram_floor_mib() && !for_sleep) {
        e = "VRAM: a reserve below " + std::to_string(vram_floor_mib()) + " MiB is too small for what is allocated "
            "after loading; the smallest safe value is " + std::to_string(vram_floor_mib());
        return false;
    }
    if ((!o.vram_elastic && !for_sleep) || !xcache.segmented()) {
        e = for_sleep ? "SLEEP needs a segmented expert cache (an elastic KV cache or --vram-elastic)"
                      : "VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)";
        return false;
    }
    if (peer.valid() && !for_sleep) { e = "VRAM: not with a second GPU as expert tier"; return false; }
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "VRAM: a prompt's loan is still out"; return false; }
    if (!ver.wait_commit(e)) return false;
    if (!apply_pending(true)) { e = "VRAM: the residency did not publish"; return false; }   // the adaptive tier's swaps in flight land first
    if (!xq_drain()) { e = "VRAM: an adaptive swap failed"; return false; }
    const cudaError_t waited = cudaDeviceSynchronize();
    if (waited != cudaSuccess) {   // the device's state is unproven: nothing more can be trusted to wait on it
        basalt::log::error("basalt serve", "VRAM: waiting for the device failed (%s): the runtime cannot be trusted to "
                         "serve on", cudaGetErrorString(waited));
        (void) cudaGetLastError();
        fatal = true;
        e = "VRAM: waiting for the device failed: " + std::string(cudaGetErrorString(waited));
        return false;
    }
    const auto t0 = Clock::now();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const int64_t want_free = (int64_t) reserve << 20, mapped = xcache.mapped_bytes();
    const int64_t before = xcache.slots();
    // what stays at least: the prompt path's smallest loan (256 tokens) and the 128 slots it must leave
    const int64_t floor_slots = std::min<int64_t>(xcache.full_slots(),
        128 + (pf_parts.empty() || pf_parts[0].first < 0 ? 0 : part_slots(pf_parts[0], 256)));
    std::string note;
    if ((int64_t) free_b < want_free) {
        const int64_t floor_b = xcache.bytes_of(floor_slots);
        int64_t keep = mapped - (want_free - (int64_t) free_b);
        if (keep < floor_b) {
            keep = floor_b;
            note = " (the cache keeps its smallest size: the prompt path's buffers)";
        }
        if (!home_given_up(xcache.slots_after_shrink(keep), e)) { e = "VRAM: " + e; return false; }
        // the homes are committed by now: whatever the shrink left or took is followed from the cache itself
        const bool shrunk = xcache.shrink(keep, e);
        const int64_t live = xcache.slots();
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= live) {
                vram_evicted.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = basalt::core::kNotResident;
            }
        if (!res_publish()) { e = "VRAM: publishing the shrunken residency failed"; return false; }   // ends the engine
        if (!shrunk) return false;
    } else if (mapped < xcache.full_bytes()) {
        std::string gerr;
        if (!xcache.grow(mapped + ((int64_t) free_b - want_free), gerr)) note = " (" + gerr + ")";
        const int64_t live = xcache.slots();
        std::string ferr;
        std::vector<std::pair<int32_t, int32_t>> keep_out;
        std::vector<int8_t> picked(host_res.size(), 0);   // one expert per refill: two slots claiming it strand one
        std::vector<int8_t> taken((size_t) live, 0);      // the slots that hold an expert, or are about to
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= 0 && host_res[i] < live) taken[(size_t) host_res[i]] = 1;
        struct Fill { int32_t slot; const uint8_t* b; int64_t bytes; int64_t pick; };   // resident only once its copy is proven
        std::vector<Fill> fills;
        for (const auto& [i, slot] : vram_evicted) {
            if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
            if (taken[(size_t) slot]) continue;   // filled by another path since the eviction (a probe, a swap): a stale record
            const int64_t layer = i / g.n_expert;
            int64_t pick = host_res[(size_t) i] < 0 && !picked[(size_t) i] ? i : -1;
            if (pick < 0) {   // back already (the adaptive tier), or claimed above: the layer's most-routed miss
                float best = -1.0f;
                for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                    const int64_t j = layer * g.n_expert + ex;
                    if (host_res[(size_t) j] >= 0 || picked[(size_t) j] ||
                        (src.complement_ready() && !src.has_resident(layer, ex))) continue;
                    const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) j];
                    if (u > best) { best = u; pick = j; }
                }
            }
            if (pick < 0) continue;
            picked[(size_t) pick] = 1;
            taken[(size_t) slot] = 1;
            const uint8_t* b = srcp->blob(layer, pick % g.n_expert);
            if (b == nullptr) {
                e = "VRAM: refilling the cache failed: an expert has no RAM copy";
                return false;
            }
            fills.push_back({slot, b, (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer), pick});
        }
        // refill in registration order (after a SLEEP the RAM copy is registered again, WAKE).  A failed refill
        // ends the runtime before anything is published.
        const auto refill_failed = [&](const std::string& why) {
            basalt::log::error("basalt serve", "%s: the runtime cannot be trusted to serve on", why.c_str());
            fatal = true;
            e = "VRAM: " + why;
            return false;
        };
        const bool repinning = src.complement_unpinned();
        if (repinning)
            std::sort(fills.begin(), fills.end(),
                      [](const Fill& x, const Fill& y) { return std::less<const uint8_t*>()(x.b, y.b); });
        for (const Fill& f : fills) {
            if (repinning && !src.repin_wait(f.b, (uint64_t) f.bytes)) return refill_failed("the RAM copy could not be registered again");
            if (!xcache.fill_slot_queued(f.slot, f.b, ferr, f.bytes)) return refill_failed("refilling the cache failed: " + ferr);
        }
        // wait before ANY residency is published: a slot claimed resident whose bytes have not landed is a wrong answer
        if (!xcache.sync_queued(ferr)) return refill_failed(ferr);
        for (const Fill& f : fills) host_res[(size_t) f.pick] = f.slot;   // proven complete, all of them
        vram_evicted.swap(keep_out);
        if (!res_publish()) { e = "VRAM: publishing the refilled residency failed"; return false; }   // ends the engine
        relend();
        // Below the loan, queue swap places for refilled experts and release RAM homes.  Prompts overwrite the
        // loan slots and need their backing.
        const int64_t loan_from = pf_parts.empty() || pf_parts[0].first < 0 ? INT64_MAX : pf_parts[0].first;
        for (const Fill& f : fills)
            if (f.slot < loan_from) home_may_go((int32_t) (f.pick / g.n_expert), (int32_t) (f.pick % g.n_expert));
        if (src.complement_ready()) {
            size_t released = 0;
            for (size_t j = 0; j < host_res.size(); ++j)
                if (host_res[j] >= 0 && host_res[j] < loan_from &&
                    src.home_release((int64_t) j / g.n_expert, (int64_t) j % g.n_expert))
                    ++released;
            const uint64_t freed = src.homes_reclaim() + src.homes_compact();
            basalt::log::info("basalt serve", "VRAM: %zu RAM homes released, %.0f MiB freed, %.0f MiB kept for the "
                              "prompt loan (slots from %lld)", released, (double) freed / 1048576.0,
                              (double) src.homes_bytes() / 1048576.0, (long long) std::min<int64_t>(loan_from, live));
        }
    }
    relend();
    cudaMemGetInfo(&free_b, &total_b);
    basalt::log::info("basalt serve", "VRAM %lld MiB kept free: the expert cache %lld -> %lld of %lld slots "
                         "(%.2f of %.2f GiB), %lld MiB free now, prompt chunk %lld, in %.0f ms%s",
                 reserve, (long long) before, (long long) xcache.slots(), (long long) xcache.full_slots(),
                 (double) xcache.mapped_bytes() / 1073741824.0, (double) xcache.full_bytes() / 1073741824.0,
                 (long long) (free_b >> 20), (long long) o.prefill_chunk,
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), note.c_str());
    char line[400];
    std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld "
                  "expert_cache_mib=%lld expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld "
                  "ram_homes_mib=%lld\n", reserve, (long long) xcache.slots(), (long long) xcache.full_slots(),
                  (long long) (xcache.mapped_bytes() >> 20), (long long) (xcache.full_bytes() >> 20),
                  (long long) (free_b >> 20), (long long) o.prefill_chunk, (long long) (src.homes_bytes() >> 20));
    if (reply != nullptr) *reply = line;
    else std::fputs(line, stdout);
    return true;
}

int QfnRuntime::init_memory() {
    // the load's own buffers and the RAM held for buffers nothing made are gone: RAM still free keeps the next-hottest
    // experts the copy left out
    if (const uint64_t held = basalt::core::host_plan_release(); held > 0)
        basalt::log::info("basalt serve", "RAM: %.2f GiB held for host buffers not made, given back",
                          (double) held / 1073741824.0);
    if (srcp == &src && src.complement_ready() && o.resident_budget == 0) {
        int64_t n_top = 0;
        // do not top up a copy of an expert ANY exclusive tier already holds — with several tiers the
        // primary-peer check alone would recreate the duplicates exclusive mode exists to avoid
        const uint64_t add = src.top_up(stages.empty() ? profile : profile_all, [&](int32_t l, int32_t e) {
            if (host_res[(size_t) l * g.n_expert + (size_t) e] >= 0) return true;
            if (peer.valid() && peer.has(l, e)) return true;
            for (size_t q = 0; q < xpeers.size(); ++q)
                if (xpeers[q] && xpeers[q]->valid() && xpeers[q]->has(l, e)) return true;
            return false;
        }, o.resident_pin, n_top);
        if (add > 0) {
            basalt::platform::watch_resident_ram(true, src.resident_bytes() + add);
            basalt::log::info("basalt generate", "RAM top-up: +%.2f GiB, %lld experts (total %.2f GiB)",
                         (double) add / 1073741824.0, (long long) n_top,
                         (double) (src.resident_bytes() + add) / 1073741824.0);
        }
    }
    report_expert_tiers();
    // from here the RAM guard watches: below its floor the engine sheds and new requests wait, and a running
    // request stops only once the RAM is critical.  The checkpoints stay through a shed: a live request's rewind and
    // the deferred copy in flight use them.
    start_guard();

    // a VRAM shrink's RAM homes stop 256 MiB above the reserve
    src.set_homes_reserve(256ull << 20);
    if (const uint64_t avail = basalt::platform::available_memory(); avail > 0)
        basalt::log::info("basalt serve", "RAM %.2f GiB free, guard %.2f GiB", (double) avail / 1073741824.0,
                          (double) guard_floor / 1073741824.0);
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
