// src/models/qwen4exp/serve/kv.cpp - kv operations.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_state.hpp"

namespace basalt::models::qwen4exp::serve {

// the expert cache never shrinks below the slots the prompt path's smallest loan needs (a 256-token chunk, and
// the 128 slots a loan leaves), so the next prompt can always be read
int64_t QfnRuntime::cache_floor_slots() {
    if (pf_parts.empty() || pf_parts[0].first < 0) return 0;
    const int64_t k = part_slots(pf_parts[0], 256);
    int64_t f = k + 128;
    if (o.prefill_auto) f = std::max<int64_t>(f, (k * 100 + auto_lend_pct - 1) / auto_lend_pct);
    return std::min<int64_t>(f, xcache.full_slots());
}

// The elastic KV's ceiling: the cells all sessions can back together before the expert cache would go below its
// floor - what they back now, plus what the free VRAM above the reserve and the cache's tail down to the floor pay
// for (kv_fit's test; past it a request is refused).  -1 without an elastic KV.
int64_t QfnRuntime::kv_ceiling() {
    if (kv_floor <= 0) return -1;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    int64_t spare = std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20));
    if (xcache.segmented()) {
        const int64_t gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
        spare += gran * basalt::program::kv_cache_spare_granules(
                            xcache.mapped_bytes(), gran, cache_floor_slots(),
                            [&](int64_t keep) { return xcache.slots_after_shrink(keep); });
    }
    std::vector<basalt::core::SessionState*> sess = {&ss};
    for (size_t b = 0; !bslot_ss.empty() && b < bslot_ss[0].size(); ++b)
        if (bslot_ss[0][b].get() != &ss) sess.push_back(bslot_ss[0][b].get());
    std::vector<int64_t> backed, max_cells;
    for (const basalt::core::SessionState* s : sess) {
        backed.push_back(basalt::core::session_kv_cells(*s));
        max_cells.push_back(s->max_cells);
    }
    return basalt::program::kv_ceiling_cells(backed, max_cells, spare, [&](size_t i, int64_t cells) {
        return (int64_t) basalt::core::session_kv_grow_bytes(*sess[i], cells);
    });
}

// the server's copy of the ceiling, sent again whenever it moves
void QfnRuntime::kv_ceiling_note() {
    const int64_t n = kv_ceiling();
    if (n < 0 || n == kv_ceiling_sent) return;
    kv_ceiling_sent = n;
    std::printf("INFO elastic_kv_ceiling=%lld\n", (long long) n);
    std::fflush(stdout);
}

// The experts the decoding slots routed lately leave CUDA0's slots from `first` on, which a prompt's loan or the
// KV is about to take: each trades places with a less-routed expert of its layer below `first` that has a RAM
// copy (a slot keeps its layer's size; the experts from `first` on come back from RAM).  One blob copy per
// trade; the table is uploaded by the caller.  `why` names the taker for the log.  `lent_out`: entries whose
// slots a loan still out holds (the prompt path's buffers, no expert), so their experts are copied from RAM.
bool QfnRuntime::move_routed_below(int64_t first, const char* why, std::string& e,
                                const std::vector<serve_loans::LentEntry>* lent_out,
                                int64_t* moved_out) {

    if (drive.d.usage.empty() || srcp != &src || !src.complement_ready() || multi_gpu || first <= 0 ||
        first >= xcache.slots())
        return true;
    const auto t0 = Clock::now();
    const auto& lay = basalt::kernels::cpu::expert_layout();
    int64_t moved = 0, routed = 0, from_ram = 0;
    std::vector<uint8_t> out_of;
    if (lent_out != nullptr && !lent_out->empty()) {
        out_of.assign(host_res.size(), 0);
        for (const auto& [i, slot] : *lent_out) out_of[(size_t) i] = 1;
    }
    std::vector<uint8_t> in_ram((size_t) g.n_expert);
    std::vector<serve_loans::RoutedTrade> trades;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const float* u = drive.d.usage.data() + (size_t) (l * g.n_expert);
        int32_t* r = host_res.data() + (size_t) (l * g.n_expert);
        for (int64_t ex = 0; ex < g.n_expert; ++ex) in_ram[(size_t) ex] = src.has_resident(l, ex) ? 1 : 0;
        trades.clear();
        routed += serve_loans::plan_routed_trades(u, r, in_ram.data(),
                                                  out_of.empty() ? nullptr : out_of.data() + (size_t) (l * g.n_expert),
                                                  (int32_t) g.n_expert, first, trades);
        for (const serve_loans::RoutedTrade& t : trades) {
            const void* from = xcache.device_slot(t.from);
            cudaMemcpyKind kind = cudaMemcpyDeviceToDevice;
            if (t.from_ram) {
                if ((from = srcp->blob(l, t.hot)) == nullptr) {
                    e = "moving an expert out of the cache's tail: its RAM copy is gone";
                    return false;
                }
                kind = cudaMemcpyHostToDevice;
                ++from_ram;
            }
            if (cudaMemcpyAsync(xcache.device_slot(t.to), from, (size_t) lay.blob_bytes(l), kind, adapt_stream) !=
                cudaSuccess) {
                e = std::string("moving an expert out of the cache's tail: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            r[t.hot] = t.to;
            r[t.cold] = t.from;
            ++moved;
        }
    }
    if (moved_out != nullptr) *moved_out = moved;
    if (moved > 0 && cudaStreamSynchronize(adapt_stream) != cudaSuccess) {
        e = std::string("moving experts out of the cache's tail: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const std::string ram_note = from_ram > 0 ? std::to_string(from_ram) + " from RAM, " : std::string();
    basalt::log::info("basalt batch", "%s: %lld of the %lld routed experts in the cache's last %lld slots moved "
                         "below them (%s%.1f ms)", why, (long long) moved, (long long) routed,
                 (long long) (xcache.slots() - first), ram_note.c_str(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

bool QfnRuntime::kv_drain(std::string& e) {
    if (!ver.wait_commit(e)) return false;
    apply_pending(true);
    if (!xq_drain()) { e = "elastic KV: an adaptive swap failed"; return false; }
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "elastic KV: a prompt's loan is still out"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("elastic KV: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

// maps the cache's tail again as far as the free VRAM above the reserve allows, and refills the slots it gets
// back: each with the expert it held, or (when that one is resident again, or has no RAM copy any more) the
// layer's most-routed expert that no GPU holds and RAM does
bool QfnRuntime::cache_regrow(std::string& e) {
    if ((!xcache.segmented() || xcache.mapped_bytes() >= xcache.full_bytes()) && vram_evicted.empty()) return true;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const int64_t room = (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20);
    if (room > 0) {
        std::string gerr;
        (void) xcache.grow(xcache.mapped_bytes() + room, gerr);   // what it could not map stays with the driver
    }
    // no room to GROW still refills what earlier rounds left mapped-but-empty: the records survive until filled
    const int64_t live = xcache.slots();
    auto usable = [&](int64_t j) {
        const int64_t l = j / g.n_expert, ex = j % g.n_expert;
        if (host_res[(size_t) j] >= 0) return false;
        // no RAM-home gate: every expert has a fill source now — the host copy when one exists,
        // the owning tier D2D (fill_from_tier below), or the mmap fallback. The old gate (only
        // RAM-resident experts eligible) rejected EVERY expert under the places-only complement
        // and stranded regrown capacity forever (the eviction records were discarded).
        // non-exclusive tiers hold duplicates of RAM copies; exclusive tiers hold the sole copy
        if (peer.valid() && !peer.exclusive() && peer.has(l, ex)) return false;
        for (size_t q = 0; q < xpeers.size(); ++q)
            if (xpeers[q] && xpeers[q]->valid() && !xpeers[q]->exclusive() && xpeers[q]->has(l, ex)) return false;
        return true;
    };
    std::vector<std::pair<int32_t, int32_t>> keep_out;
    std::vector<std::pair<int32_t, int32_t>> refilled;   // (expert, slot): resident only once both streams prove it
    std::vector<int8_t> picked(host_res.size(), 0);   // one expert per regrow: two slots claiming it strand one
    bool any_tier_fill = false;   // any regrow refill came D2D from a tier (adapt_stream, synced below)
    std::string ferr;
    for (const auto& [i, slot] : vram_evicted) {
        if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
        const int64_t layer = i / g.n_expert;
        int64_t pick = usable(i) && !picked[(size_t) i] ? i : -1;
        if (pick < 0) {
            float best = -1.0f;
            for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                const int64_t j = layer * g.n_expert + ex;
                if (!usable(j) || picked[(size_t) j]) continue;
                const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) j];
                if (u > best) { best = u; pick = j; }
            }
        }
        if (pick < 0) continue;
        picked[(size_t) pick] = 1;
        // the owning tier fills the slot directly (D2D, no host transit) when it holds the expert;
        // the host copy is the fallback for an expert no GPU holds
        bool via_tier = fill_from_tier(slot, layer, pick % g.n_expert, adapt_stream);
        if (!via_tier) {
            const uint8_t* b = srcp->blob(layer, pick % g.n_expert);
            if (b == nullptr || !xcache.fill_slot_queued(slot, b, ferr,
                    (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer))) {
                e = "elastic KV: refilling the cache failed: " + ferr;
                return false;
            }
        }
        refilled.emplace_back((int32_t) pick, slot);
        if (via_tier) any_tier_fill = true;
    }
    // the D2D refills run on adapt_stream, the host ones on stream 0: wait for both before ANY residency is
    // published - a slot claimed resident whose bytes have not landed is a wrong answer. An entry the syncs did
    // not prove stays simply not-resident (its expert is on a tier or in the file: slower, never wrong).
    if (any_tier_fill && cudaStreamSynchronize(adapt_stream) != cudaSuccess) {
        e = "elastic KV: waiting for a tier refill failed: " + std::string(cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    if (!xcache.sync_queued(ferr)) { e = "elastic KV: " + ferr; return false; }
    for (const auto& [pick, slot] : refilled) host_res[(size_t) pick] = slot;   // proven complete, all of them
    vram_evicted.swap(keep_out);   // after the syncs: a failure above leaves the records retryable
    if (!res_upload()) {   // the device tables are what decode reads: divergence is untrusted
        e = "elastic KV: publishing the regrown residency failed";
        fatal = true;
        return false;
    }
    relend();
    return true;
}

// The experts the KV just took CUDA0's slots from take the peer's slots of less-routed experts (by the routing counts,
// then the profile's rank), so the next most-routed experts stay on a GPU while the KV holds CUDA0's tail.  Between
// windows: the copies come from the RAM copy and land before it returns.  --peer-landing: every tier takes its share
// of the displaced (the primary first, then each further tier in the order the tiers were given), so a landed expert
// decodes on a GPU instead of streaming from RAM; without it further tiers never participate (the old behavior).
bool QfnRuntime::peer_take(const std::vector<int32_t>& off, std::string& e) {
    const bool landing = o.peer_landing;
    if (off.empty() || !peer.valid() || peer.exclusive() || peer.asleep()) return true;
    if (!landing && !xpeers.empty()) return true;
    const auto t0 = Clock::now();
    auto used = [&](int32_t i) { return drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) i]; };
    auto rank = [&](int32_t i) { return prof_rank.empty() ? 0 : prof_rank[(size_t) i]; };
    auto better = [&](int32_t a, int32_t b) {
        const float ua = used(a), ub = used(b);
        return ua != ub ? ua > ub : rank(a) < rank(b);
    };
    (void) t0;   // kept for the log below when a tier takes experts
    // tiers fastest-first (bandwidth order), so a hot evictee takes the fastest tier with room; the cascade
    // carries each tier's replacement victims downstream as candidates — only the last leftovers reach RAM
    const size_t nt = landing ? 1 + xpeers.size() : 1;
    auto tier = [&](size_t i) -> basalt::core::PeerExperts& { return i == 0 ? peer : *xpeers[i - 1]; };
    std::vector<size_t> order(nt);
    for (size_t t = 0; t < nt; ++t) order[t] = t;
    if (nt > 1)
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            // peer_gbps is in tier order (gpu.cpp pushes per chosen card): tier t -> peer_gbps[t]
            const size_t na = a < o.peer_gbps.size() ? a : 0, nb = b < o.peer_gbps.size() ? b : 0;
            return o.peer_gbps[na] > o.peer_gbps[nb];
        });
    std::vector<int32_t> cand = off;   // the pool: the KV-displaced, then each tier's replacement victims
    std::vector<int32_t> deferred_out;   // victims pending on tier 0's prompt loan: homeless for downstream tiers
    for (size_t oi = 0; oi < nt; ++oi) {
    const size_t t = order[oi];
    basalt::core::PeerExperts& pe = tier(t);
    if (!pe.valid() || pe.asleep()) continue;
    // exclusive tiers take their landings through the transactional path (preserve victim -> RAM
    // place -> copy -> commit); non-exclusive tiers use the plain place()
    const bool excl = pe.exclusive();
    pe.apply_pending(true);
    const std::vector<int32_t>& pres = pe.residency();
    // a candidate another tier holds (resident or incoming) is not this tier's to take — except a
    // victim an earlier tier DEFERRED to the prompt loan: its slot's refill holds the incomer, not
    // it, so it is genuinely homeless and the downstream tier may take it (accepted risk: if the loan
    // is cancelled the expert exists on two GPUs — identical bytes, not corruption)
    std::vector<int8_t> elsewhere((size_t) g.n_layers * g.n_expert, 0);
    for (size_t u = 0; u < nt; ++u) {
        if (u == t || !tier(u).valid()) continue;
        const std::vector<int32_t>& ru = tier(u).residency();
        for (size_t i = 0; i < ru.size(); ++i) if (ru[i] >= 0) elsewhere[i] = 1;
        for (const size_t iu : tier(u).incoming()) if (iu < elsewhere.size()) elsewhere[iu] = 1;
    }
    for (const int32_t v : deferred_out) elsewhere[(size_t) v] = 0;
    // free spare slots first: the tier grows, nobody loses a home
    std::vector<std::pair<int32_t, int32_t>> want;   // (slot or -1 for a free one, expert)
    std::vector<int8_t> in_want((size_t) g.n_layers * g.n_expert, 0);   // this round already placed it: no replacement too
    {
        std::vector<int32_t> take;
        for (const int32_t i : cand)
            if (!elsewhere[(size_t) i] && pres[(size_t) i] < 0) take.push_back(i);
        std::sort(take.begin(), take.end(), [&](int32_t x, int32_t y) { return better(x, y) || (!better(y, x) && x < y); });
        const size_t n = std::min(take.size(), pe.free_slots().size());
        for (size_t k = 0; k < n; ++k) { want.emplace_back(-1, take[k]); in_want[(size_t) take[k]] = 1; }
        if (n > 0)
            basalt::log::info("basalt serve", "elastic KV: tier %zu takes %zu of the %zu displaced into its spare slots",
                              t, n, cand.size());
    }
    // then replacement: the hottest remaining candidates against this tier's coldest residents
    std::vector<std::array<int32_t, 3>> due;   // (tier slot, its expert, the expert it takes)
    {
        // one pool when every layer's blobs are one size (a slot takes any layer's expert), else one per layer
        const bool xq = t == 0 ? xq_across : false;   // further tiers are never the single-pool size match
        const int64_t pools = xq ? 1 : g.n_layers;
        auto pool_of = [&](size_t i) { return xq ? (size_t) 0 : i / (size_t) g.n_expert; };
        std::vector<std::vector<int32_t>> in((size_t) pools), on((size_t) pools);
        for (const int32_t i : cand)
            if (!elsewhere[(size_t) i] && !in_want[(size_t) i] && pres[(size_t) i] < 0) in[pool_of((size_t) i)].push_back(i);
        for (size_t i = 0; i < pres.size(); ++i)
            if (pres[i] >= 0 && !in[pool_of(i)].empty()) on[pool_of(i)].push_back((int32_t) i);
        for (int64_t p = 0; p < pools; ++p) {
            std::vector<int32_t>& a = in[(size_t) p];
            std::vector<int32_t>& b = on[(size_t) p];
            const size_t n = std::min(a.size(), b.size());
            if (n == 0) continue;
            std::sort(a.begin(), a.end(), [&](int32_t x, int32_t y) { return better(x, y) || (!better(y, x) && x < y); });
            std::partial_sort(b.begin(), b.begin() + (ptrdiff_t) n, b.end(),
                              [&](int32_t x, int32_t y) { return better(y, x) || (!better(x, y) && x > y); });
            for (size_t k = 0; k < n && better(a[k], b[k]); ++k) due.push_back({pres[(size_t) b[k]], b[k], a[k]});
        }
        for (const auto& d : due) want.emplace_back(d[0], d[2]);
    }
    // the due triples name each replacement's victim (d[1]) and its slot (d[0]): snapshot the victims
    // before place() mutates residency — pres is expert->slot and must never be indexed by a slot
    std::vector<std::array<int32_t, 3>> due_all;   // kept whole: the deferred path enqueues the triple
    for (const auto& d : due) due_all.push_back(d);
    std::vector<int32_t> victims;
    for (const auto& d : due_all) victims.push_back(d[1]);
    // replacements can ride the prompt loan's refill (peer_due); free-slot landings place straight away —
    // a spare slot is never lent, so there is no loan to ride
    if (t == 0 && peer_defer) {
        std::vector<int32_t> after;   // rebuild: what is still homeless after this tier's handoffs
        {
            std::vector<int8_t> gone((size_t) g.n_layers * g.n_expert, 0);
            for (const auto& [slot, i] : want) gone[(size_t) i] = 1;   // placed here or pending on the loan
            for (const int32_t i : cand)
                if (!gone[(size_t) i]) after.push_back(i);
        }
        // the loan's consumers expect {slot, victim, incoming}: enqueue the ORIGINAL triples
        for (const auto& d : due_all) peer_due.push_back(d);
        peer_due_off += (int64_t) cand.size();
        for (const int32_t v : victims) { after.push_back(v); deferred_out.push_back(v); }   // homeless once the loan refills
        cand = std::move(after);
        std::vector<std::pair<int32_t, int32_t>> direct;
        for (const auto& [slot, i] : want)
            if (slot < 0) direct.emplace_back(slot, i);
        if (!direct.empty()) {
            int64_t moved = 0;
            if (!(excl ? pe.exclusive_place(direct, moved, e) : pe.place(direct, moved, e))) { e = "elastic KV: " + e; return false; }
            if (moved > 0)
                basalt::log::info("basalt serve", "elastic KV: tier 0 took %lld of the %zu displaced into its spare slots",
                                  (long long) moved, cand.size());
        }
        continue;
    }
    int64_t moved = 0;
    if (!(excl ? pe.exclusive_place(want, moved, e) : pe.place(want, moved, e))) { e = "elastic KV: " + e; return false; }
    if (moved > 0)
        basalt::log::info("basalt serve", "elastic KV: tier %zu took %lld of the %zu experts the KV moved off CUDA0 (%.1f ms)",
                          t, (long long) moved, cand.size(), std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    // the next tier's candidates: those still homeless, plus this tier's replacement victims (freshly
    // displaced) — deduped (a candidate both nonresident now and a victim would enter twice)
    {
        std::vector<int8_t> seen((size_t) g.n_layers * g.n_expert, 0);
        std::vector<int32_t> next;
        const std::vector<int32_t>& after = pe.residency();
        for (const int32_t i : cand)
            if (after[(size_t) i] < 0 && !seen[(size_t) i]) { next.push_back(i); seen[(size_t) i] = 1; }
        for (const int32_t v : victims)
            if (!seen[(size_t) v]) { next.push_back(v); seen[(size_t) v] = 1; }
        cand = std::move(next);
    }
    }
    return true;
}

// The prompt split lent the peer's slots `lent` (expert, slot): a due handoff into one of them gives the slot its new
// expert, so the loan's refill copies that one instead of the old
void QfnRuntime::peer_due_lent(std::vector<std::pair<int32_t, int32_t>>& lent) {
    if (peer_due.empty()) return;
    std::vector<int32_t> at((size_t) peer.cache().slots(), -1);   // slot -> its entry in `lent`
    for (size_t j = 0; j < lent.size(); ++j)
        if (lent[j].second >= 0 && lent[j].second < (int32_t) at.size()) at[(size_t) lent[j].second] = (int32_t) j;
    size_t kept = 0;
    for (const auto& d : peer_due) {
        const int32_t j = d[0] >= 0 && d[0] < (int32_t) at.size() ? at[(size_t) d[0]] : -1;
        if (j >= 0 && lent[(size_t) j].first == d[1] && host_res[(size_t) d[2]] < 0) {
            lent[(size_t) j].first = d[2];
            ++peer_due_lent_n;
        } else {
            peer_due[kept++] = d;
        }
    }
    peer_due.resize(kept);
}

// before the first window: the due handoffs no loan took are copied now
bool QfnRuntime::peer_due_apply(std::string& e) {
    peer_defer = false;
    if (peer_due.empty() && peer_due_lent_n == 0) return true;
    const auto t0 = Clock::now();
    std::vector<std::pair<int32_t, int32_t>> want;
    const std::vector<int32_t>& pres = peer.residency();
    for (const auto& d : peer_due)
        if (pres[(size_t) d[1]] == d[0] && pres[(size_t) d[2]] < 0 && host_res[(size_t) d[2]] < 0) want.emplace_back(d[0], d[2]);
    peer_due.clear();
    int64_t moved = 0;
    if (!want.empty() && !peer.place(want, moved, e)) { e = "elastic KV: " + e; return false; }
    basalt::log::info("basalt serve", "elastic KV: the peer took %lld of the %lld experts the KV moved off CUDA0 (%lld "
                      "with the prompt's loan, the rest in %.1f ms)", (long long) (moved + peer_due_lent_n), (long long) peer_due_off,
                      (long long) peer_due_lent_n,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    peer_due_lent_n = 0;
    peer_due_off = 0;
    return true;
}

// `shrink` false: only VRAM that is free now (a prompt read is running beside the windows, its loan in the
// cache's last slots) - false with `e` empty when that is not enough
// `min_cells`: when `cells` would take the cache below its floor, as many as leave it, down to these
bool QfnRuntime::kv_fit(basalt::core::SessionState& s, int64_t cells, std::string& e, bool shrink, int64_t min_cells) {
    kv_short = false;
    if (kv_floor <= 0) return true;
    cells = std::min<int64_t>(std::max<int64_t>(cells, kv_floor), s.max_cells);
    int64_t add = (int64_t) basalt::core::session_kv_grow_bytes(s, cells);
    if (add <= 0) return true;
    const auto t0 = Clock::now();
    const int64_t had = basalt::core::session_kv_cells(s);
    // --kv-max-mib: the sessions' backed KV together stays under this budget; past it a request waits for
    // slots to park or end, the same refusal the cache floor gives (0: no cap)
    if (o.kv_max_mib > 0) {
        // every OTHER session's current backing (the requested session's target counts once, below)
        std::vector<basalt::core::SessionState*> capped;
        if (&ss != &s) capped.push_back(&ss);
        for (size_t b = 0; !bslot_ss.empty() && b < bslot_ss[0].size(); ++b)
            if (bslot_ss[0][b].get() != &ss && bslot_ss[0][b].get() != &s) capped.push_back(bslot_ss[0][b].get());
        uint64_t together = basalt::core::session_kv_bytes_for(s, cells);
        for (const basalt::core::SessionState* o_s : capped)
            together += basalt::core::session_kv_bytes_for(*o_s, basalt::core::session_kv_cells(*o_s));
        const uint64_t budget = (uint64_t) o.kv_max_mib << 20;
        if (together > budget) {
            kv_short = true;
            e = "elastic KV: " + std::to_string(cells) + " cells would take the sessions' KV past the --kv-max-mib " +
                std::to_string(o.kv_max_mib) + " budget (" + std::to_string(together >> 20) + " MiB with this request)";
            return false;
        }
    }
    if (shrink && !kv_drain(e)) return false;
    const int64_t before = xcache.slots();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    int64_t room = std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20));
    if (!shrink && add > room) { e.clear(); return false; }
    // the KV of idle conversations whose time is up goes before the expert cache's slots, any idle one's before
    // a refusal
    int64_t parked = 0;
    auto park = [&](bool any) {
        const int64_t got = add > room ? park_idle(&s, add - room, any, e) : 0;
        if (got > 0) {
            parked += got;
            cudaMemGetInfo(&free_b, &total_b);
            room = std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20));
        }
        return got >= 0;
    };
    if (!park(false)) return false;
    if (add > room && xcache.segmented()) {
        const int64_t gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
        auto keep_for = [&](int64_t a) {
            return std::max<int64_t>(0, (xcache.mapped_bytes() - (a - room)) / gran * gran);
        };
        const int64_t floor = cache_floor_slots();
        auto leaves_floor = [&](int64_t c) {
            const int64_t a = (int64_t) basalt::core::session_kv_grow_bytes(s, c);
            return a <= room || xcache.slots_after_shrink(keep_for(a)) >= floor;
        };
        if (!leaves_floor(cells) && !park(true)) return false;
        if (!leaves_floor(cells)) {
            // the most cells on the 256-cell grid that leave it, down to `min_cells`
            int64_t best = -1;
            if (min_cells > 0 && min_cells < cells && leaves_floor(min_cells)) {
                best = min_cells;
                for (int64_t lo = min_cells / 256 + 1, hi = cells / 256; lo <= hi;) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    if (mid * 256 > min_cells && leaves_floor(mid * 256)) { best = mid * 256; lo = mid + 1; }
                    else hi = mid - 1;
                }
            }
            if (best < 0) {
                kv_short = true;
                const int64_t want = min_cells > 0 && min_cells < cells ? min_cells : cells;
                e = "elastic KV: " + std::to_string(want) + " cells of KV (+" +
                    std::to_string((int64_t) basalt::core::session_kv_grow_bytes(s, want) >> 20) +
                    " MiB) would take the expert cache below the " + std::to_string(floor) +
                    " slots the next prompt chunk needs (" + std::to_string(xcache.slots()) + " now, " +
                    std::to_string(room >> 20) + " MiB free above the reserve)";
                return false;
            }
            cells = best;
            add = (int64_t) basalt::core::session_kv_grow_bytes(s, cells);
        }
    }
    if (add > room && xcache.segmented()) {
        // whole tail segments: everything from the first one at or past `keep` goes
        const int64_t gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
        const int64_t keep = std::max<int64_t>(0, (xcache.mapped_bytes() - (add - room)) / gran * gran);
        // move_routed_below reports how many trades it actually made: a round that moved nothing
        // leaves the tail slots truthful (host_res still matches their contents), so the tier
        // landing below stays safe. A round that DID trade leaves stale tail contents — then the
        // landing must not run (the identity hazard), and the mmap is the displaced experts' source.
        int64_t mrb = 0;
        if (kv_keep_routed && !move_routed_below(xcache.slots_after_shrink(keep), "elastic KV", e, nullptr, &mrb)) return false;
        // exclusive zero-RAM: land the displaced on the tiers BEFORE the shrink destroys their
        // only copies — D2D from the still-live main-card slots, spares first (fastest tier first).
        // ONLY when move_routed_below did not run: it swaps a hot expert into a retained slot and
        // leaves the tail slot holding the HOT expert's weights while host_res still maps the cold
        // one there — copying that slot would publish the cold expert with the hot one's weights.
        // (multi_gpu boots disable move_routed_below entirely, but this must not depend on config.)
        if (peer.valid() && peer.exclusive() && mrb == 0) {
            const int64_t first_live = xcache.slots_after_shrink(keep);
            std::vector<int32_t> displaced;
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] >= first_live) displaced.push_back((int32_t) i);
            const size_t nt = 1 + xpeers.size();
            auto tier = [&](size_t i) -> basalt::core::PeerExperts& { return i == 0 ? peer : *xpeers[i - 1]; };
            std::vector<size_t> order(nt);
            for (size_t t = 0; t < nt; ++t) order[t] = t;
            if (nt > 1)
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    const size_t na = a < o.peer_gbps.size() ? a : 0, nb = b < o.peer_gbps.size() ? b : 0;
                    return o.peer_gbps[na] > o.peer_gbps[nb];
                });
            int64_t landed_all = 0;
            for (size_t oi = 0; oi < nt; ++oi) {
                basalt::core::PeerExperts& pe = tier(order[oi]);
                if (!pe.valid() || pe.asleep()) continue;
                // no D6 reclamation here: this landing can run beside a decoding slot whose tier reads are
                // still streaming, and a reclaimed slot is one an in-flight read may hold (mixed bytes land
                // in a main-card slot and get published as an expert). Reclaim only at the encoder's
                // device-synced quiet (vision.cpp); exhaustion here keeps the documented fallback.
                std::vector<int32_t> landed;
                if (!pe.exclusive_land_from_main(displaced, host_res.data(), g.n_expert, xcache, landed, e))
                    { e = "elastic KV: " + e; return false; }
                if (!landed.empty()) {
                    landed_all += (int64_t) landed.size();
                    // published resident on the tier: the main card no longer needs it, and decode
                    // can dispatch there the moment the residency tables upload
                    for (const int32_t i : landed) displaced.erase(std::remove(displaced.begin(), displaced.end(), i), displaced.end());
                    basalt::log::info("basalt serve", "elastic KV: tier landed %zu displaced experts D2D from the main card "
                                     "(%zu left after this tier)", landed.size(), displaced.size());
                }
            }
            (void) landed_all;
        }
        bool shrunk = xcache.shrink(keep, e);
        const int64_t live = xcache.slots();   // a partial shrink still moved the live boundary
        std::vector<int32_t> off;
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= live) {
                vram_evicted.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = basalt::core::kNotResident;
                off.push_back((int32_t) i);
            }
        if (!res_upload()) { e = "elastic KV: publishing the shrunken residency failed"; fatal = true; return false; }
        if (!shrunk)
            { e = "elastic KV: " + e; return false; }   // residency reconciled and published above either way
        relend();
        // a long prompt's cells take a block of CUDA0's cache: its experts go to the peer; a short request's few
        // are left to the adaptive rounds
        if (cells - had >= kPeerTakeCells && !peer_take(off, e)) return false;
    }
    if (!basalt::core::session_kv_map(s, cells, e)) { e = "elastic KV: " + e; return false; }
    if (parked > 0 && !cache_regrow(e)) return false;   // the rest of what they held is the cache's again
    ++kv_moves;
    basalt::log::info("basalt serve", "elastic KV: %lld cells backed (+%.0f MiB), the expert cache %lld -> %lld "
                         "slots, in %.1f ms", (long long) basalt::core::session_kv_cells(s),
                 (double) add / 1048576.0, (long long) before, (long long) xcache.slots(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    kv_ceiling_note();
    return true;
}

bool QfnRuntime::kv_release(basalt::core::SessionState& s, int64_t cells, std::string& e) {
    if (kv_floor <= 0) return true;
    cells = std::min<int64_t>(std::max<int64_t>(cells, kv_floor), s.max_cells);
    if (basalt::core::session_kv_bytes_for(s, basalt::core::session_kv_cells(s)) <=
        basalt::core::session_kv_bytes_for(s, cells)) return true;
    const auto t0 = Clock::now();
    if (!kv_drain(e)) return false;
    const int64_t before = xcache.slots(), had = basalt::core::session_kv_cells(s);
    if (!basalt::core::session_kv_unmap(s, cells, e)) { e = "elastic KV: " + e; return false; }
    if (!cache_regrow(e)) return false;
    ++kv_moves;
    basalt::log::info("basalt serve", "elastic KV: %lld -> %lld cells backed, the expert cache %lld -> %lld "
                         "slots, in %.1f ms", (long long) had, (long long) basalt::core::session_kv_cells(s),
                 (long long) before, (long long) xcache.slots(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    kv_ceiling_note();
    return true;
}

// the elastic KV's spare cells back to the expert cache: every session keeps what it holds (the solo session
// `ss_keep` cells, a decoding slot its next window too), idle ones first; `skip` and slot `skip_slot` are left
// alone, and it stops once `enough` (if set) is true
bool QfnRuntime::kv_give_back(int64_t ss_keep, const basalt::core::SessionState* skip, int skip_slot, const std::function<bool()>& enough, int64_t& given, std::string& e) {
    std::vector<basalt::core::SessionState*> sess;
    std::vector<basalt::program::KvHold> holds;
    auto add = [&](basalt::core::SessionState& s, int64_t keep, bool active) {
        if (&s == skip) return;
        for (size_t i = 0; i < sess.size(); ++i)
            if (sess[i] == &s) {
                holds[i].keep = std::max(holds[i].keep, keep);
                holds[i].active = holds[i].active || active;
                return;
            }
        sess.push_back(&s);
        holds.push_back({basalt::core::session_kv_cells(s), keep, active});
    };
    add(ss, ss_keep, false);
    for (size_t b = 0; !bslot_ss.empty() && b < bslot_ss[0].size() && b < bs.size(); ++b) {
        if ((int) b == skip_slot) continue;
        const BSlot& sb = bs[b];
        add(*bslot_ss[0][b], std::max<int64_t>((int64_t) sb.ids.size(), sb.active ? sb.p + kKvWindowCells : 0),
            sb.active);
    }
    for (const auto& [i, keep] : basalt::program::kv_giveback_order(holds, kv_floor)) {
        if (holds[(size_t) i].backed < 0) continue;
        if (!kv_release(*sess[(size_t) i], keep, e)) return false;
        given += holds[(size_t) i].backed - basalt::core::session_kv_cells(*sess[(size_t) i]);
        if (enough && enough()) break;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
