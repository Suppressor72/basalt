// RAM homes of the resident expert copy (--vram-elastic): taking, releasing, reclaiming and compacting them after an
// adaptive swap has happened, the refusals while an exchange is in flight, the RAM reserve, and a loan's whole cycle;
// then the swap arena itself, with two blob sizes: a guarded release, turnover past its size, what its places hold,
// and a real tier's handoff on a second device.  A synthetic expert file and a small GPU expert cache; needs a CUDA
// device (exits 77 without one).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct TempDirectory {
    fs::path path;
    TempDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("basalt-homes-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

int homes() {
    constexpr int64_t layers = 2, experts = 128, held = 50;   // the GPU cache holds experts [0, held) of each layer
    TempDirectory dir;
    basalt::kernels::cpu::NativeFmt fmt;
    std::string err;
    require(basalt::kernels::cpu::native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640, fmt, err), err);
    const uint64_t blob = (uint64_t) fmt.bytes, layer_bytes = blob * experts;
    std::ostringstream text;
    for (int64_t l = 0; l < layers; ++l)
        text << l << ' ' << GGML_TYPE_IQ3_XXS << ' ' << GGML_TYPE_IQ4_NL << ' ' << (uint64_t) l * layer_bytes << ' '
             << blob << '\n';
    {
        std::ofstream out(dir.path / "experts.bin", std::ios::binary);
        std::vector<char> b((size_t) blob);
        for (int64_t i = 0; i < layers * experts; ++i) {
            for (size_t k = 0; k < b.size(); ++k) b[k] = (char) (i * 31 + (int64_t) k * 7 + 1);
            out.write(b.data(), (std::streamsize) b.size());
        }
        require((bool) out, "could not write the synthetic experts");
    }
    require(basalt::kernels::cpu::expert_layout_load_text(text.str(), layers, experts, err, 2560, 640), err);

    FileExpertSource src;
    require(src.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err), err);
    ExpertCache cache;
    require(cache.open_sized(std::vector<int64_t>((size_t) (layers * held), (int64_t) blob), layers, experts, err), err);
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < held; ++e) {
            const int32_t slot = cache.admit(l, e);
            require(slot >= 0 && cache.fill_slot_blocking(slot, src.blob(l, e), err, (int64_t) blob), "cache fill " + err);
        }
    require(src.pin_cache_complement(cache, err, false, {}, -1, 0), err);
    require(src.reserve_exchanges(4, err), err);

    // an adaptive swap lands: from here the exchange table stays allocated (the case a plain emptiness guard misses)
    require(src.has_resident(0, 60) && !src.has_resident(0, 0), "start state");
    std::vector<uint8_t> out_blob(src.blob(0, 0), src.blob(0, 0) + blob);
    std::copy(out_blob.begin(), out_blob.end(), src.exchange_buffer(0));
    require(src.stage_exchange(0, 60, 0, 0), "stage_exchange");
    require(src.exchanges_staged() && src.commit_exchanges() == 1, "commit_exchanges");
    require(src.has_resident(0, 0) && !src.has_resident(0, 60), "the swap moved the place");

    // homes for the cache's experts the copy does not hold (a shrink giving them back)
    std::vector<std::pair<int32_t, int32_t>> give;
    for (int32_t l = 0; l < layers; ++l)
        for (int32_t e = 0; e < held; ++e)
            if (!src.has_resident(l, e)) give.emplace_back(l, e);
    require(give.size() == (size_t) (layers * held - 1), "give list");
    std::vector<uint8_t*> dst;
    require(src.homes_take(give, err, dst), "homes_take: " + err);
    for (size_t k = 0; k < give.size(); ++k) std::copy(src.blob(give[k].first, give[k].second),
                                                      src.blob(give[k].first, give[k].second) + blob, dst[k]);
    // (blob() reads the file for these: no copy exists yet)
    src.homes_commit();
    require(src.has_resident(1, 3) && src.equals_file(1, 3, src.blob(1, 3)), "a homed expert reads its file bytes");
    uint64_t homed = src.homes_bytes();
    require(homed >= (uint64_t) give.size() * blob && homed > (192ull << 20), "several regions were taken");

    // every expert but each 20th goes back into a slot: the regions with a survivor stay, an empty one is returned
    std::vector<std::pair<int32_t, int32_t>> keep;
    for (size_t k = 0; k < give.size(); ++k) {
        if (k % 20 == 0) keep.push_back(give[k]);
        else require(src.home_release(give[k].first, give[k].second), "home_release");
    }
    const uint64_t returned = src.homes_reclaim();
    require(returned > 0 && src.homes_bytes() + returned == homed, "a region with no expert was not returned");
    homed -= returned;
    require(src.homes_bytes() > (96ull << 20), "regions with a survivor were freed");

    // an exchange in flight: no new take, no compaction
    std::copy(out_blob.begin(), out_blob.end(), src.exchange_buffer(1));
    require(src.stage_exchange(0, 61, 60, 1), "second stage_exchange");
    std::vector<uint8_t*> none;
    require(!src.homes_take({{0, 62}}, err, none) && err.find("in flight") != std::string::npos, "take with a swap staged");
    require(src.homes_compact() == 0 && src.homes_bytes() == homed, "compaction with a swap staged");
    require(src.commit_exchanges() == 1, "second commit_exchanges");

    // the exchange table is allocated and stays so: compaction still runs and frees the sparse regions
    const uint64_t freed = src.homes_compact();
    require(freed > 0 && freed + src.homes_bytes() == homed, "compaction did not report the net bytes freed");
    require(src.homes_bytes() == keep.size() * blob, "compaction after an adaptive swap kept more than the survivors");
    for (const auto& [l, e] : keep)
        require(src.has_resident(l, e) && src.equals_file(l, e, src.blob(l, e)), "a survivor lost its bytes");
    for (size_t k = 0; k < give.size(); ++k)
        if (k % 20 != 0) require(!src.has_resident(give[k].first, give[k].second), "a released expert still has a place");
    require(src.homes_compact() == 0, "dense homes reported a second saving");

    // the RAM reserve counts against the budget
    src.set_homes_reserve(~0ull >> 1);
    const uint64_t kept_bytes = src.homes_bytes();
    require(!src.homes_take({{0, 2}}, err, none) && !err.empty() && src.homes_bytes() == kept_bytes,
            "a take that leaves less than the reserve free was accepted");
    src.set_homes_reserve(0);
    const uint64_t before = src.homes_bytes();
    require(src.homes_take({{0, 2}}, err, none), "take after the reserve is lifted: " + err);
    src.homes_abort();
    require(src.homes_bytes() == before && !src.has_resident(0, 2), "an aborted take left a region or a place");

    // a loan's cycle (an image's arena): experts that have no RAM copy take homes, and give every one back once
    // their slots are refilled - the loan's own regions returned whole, an earlier loan's left alone (by its
    // release and by an abort), no spare place left behind
    const int64_t places = src.spares_free();
    const uint64_t before_loan = src.homes_bytes();
    const std::vector<std::pair<int32_t, int32_t>> earlier = {{0, 5}, {1, 7}};
    const std::vector<std::pair<int32_t, int32_t>> loan = {{1, 13}, {0, 2}, {1, 12}};
    for (const auto& [l, e] : earlier) require(!src.has_resident(l, e), "an earlier loaned expert already had a home");
    for (const auto& [l, e] : loan) require(!src.has_resident(l, e), "a loaned expert already had a home");
    require(!src.has_resident(1, 14), "the expert of the aborted take already had a home");
    std::vector<uint8_t*> earlier_room;
    require(src.homes_take(earlier, err, earlier_room) && earlier_room.size() == earlier.size(), "an earlier loan's take: " + err);
    src.homes_commit();
    for (const auto& [l, e] : earlier) require(src.home_release(l, e), "an earlier loaned expert was not released");
    require(src.homes_bytes() == before_loan + earlier.size() * blob, "the earlier loan's region is still held");

    // an aborted take gives back exactly what it took: the earlier loan's empty region stays
    const int64_t places_at_abort = src.spares_free();
    const uint64_t held_at_abort = src.homes_bytes();
    std::vector<uint8_t*> room;
    require(src.homes_take({{1, 14}}, err, room) && room.size() == 1, "a take to abort: " + err);
    src.homes_abort();
    require(src.homes_bytes() == held_at_abort && src.spares_free() == places_at_abort,
            "an aborted take did not give back exactly what it took");
    require(!src.has_resident(1, 14), "an aborted expert still has a place");

    const uint64_t from = src.homes_end();
    require(src.homes_take(loan, err, room) && room.size() == loan.size(), "a loan's take: " + err);
    for (size_t k = 0; k < loan.size(); ++k)
        std::copy(src.blob(loan[k].first, loan[k].second), src.blob(loan[k].first, loan[k].second) + blob, room[k]);
    src.homes_commit();
    for (size_t k = 0; k < loan.size(); ++k)
        require(src.has_resident(loan[k].first, loan[k].second) && src.blob(loan[k].first, loan[k].second) == room[k],
                "a loaned expert does not read its home");
    for (const auto& [l, e] : loan) require(src.home_release(l, e), "a loaned expert was not released");
    const uint64_t loaned = src.homes_reclaim(from);
    require(loaned == loan.size() * blob && src.homes_bytes() == before_loan + earlier.size() * blob,
            "a loan's reclaim returned more or less than its own region");
    require(src.homes_reclaim() == earlier.size() * blob && src.homes_bytes() == before_loan,
            "the earlier loan's region was not returned");
    require(src.spares_free() == places, "released homes left spare places behind");
    for (const auto& [l, e] : loan) require(!src.has_resident(l, e), "a released loaned expert still has a place");
    for (const auto& [l, e] : earlier) require(!src.has_resident(l, e), "a released earlier expert still has a place");
    return 0;
}

// The swap arena (the places the adaptive swaps give their victims), with two blob sizes: a place goes back only
// through the expert that holds it, at the offset it holds, and only inside the arena; the arena turns over past its
// size, each place holding its expert's bytes; the arena counted by what its places hold; and a real tier's handoff on
// a second device, by its outcome.
int places() {
    constexpr int64_t layers = 2, experts = 64, held = 20, per_size = 8;   // the GPU cache holds experts [0, held) of each layer
    TempDirectory dir;
    basalt::kernels::cpu::NativeFmt f0, f1;
    std::string err;
    require(basalt::kernels::cpu::native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640, f0, err), err);
    require(basalt::kernels::cpu::native_fmt(GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, 2560, 640, f1, err), err);
    const uint64_t blob0 = (uint64_t) f0.bytes, blob1 = (uint64_t) f1.bytes;
    require(blob0 != blob1, "the two layers were meant to have two blob sizes");
    const auto bytes_of = [&](int64_t l) -> uint64_t { return l == 0 ? blob0 : blob1; };
    std::ostringstream text;
    text << 0 << ' ' << GGML_TYPE_IQ3_XXS << ' ' << GGML_TYPE_IQ4_NL << ' ' << 0 << ' ' << blob0 << '\n'
         << 1 << ' ' << GGML_TYPE_IQ4_NL << ' ' << GGML_TYPE_IQ4_NL << ' ' << blob0 * (uint64_t) experts << ' ' << blob1 << '\n';
    {
        std::ofstream out(dir.path / "experts.bin", std::ios::binary);
        std::vector<char> b((size_t) std::max(blob0, blob1));
        for (int64_t l = 0; l < layers; ++l)
            for (int64_t e = 0; e < experts; ++e) {
                const uint64_t bytes = bytes_of(l);
                for (uint64_t k = 0; k < bytes; ++k) b[(size_t) k] = (char) ((l * experts + e) * 131 + (int64_t) k * 29 + 7);
                out.write(b.data(), (std::streamsize) bytes);
            }
        require((bool) out, "could not write the synthetic experts");
    }
    require(basalt::kernels::cpu::expert_layout_load_text(text.str(), layers, experts, err, 2560, 640), err);

    FileExpertSource src;
    require(src.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err), err);
    ExpertCache cache;
    std::vector<int64_t> sizes;
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < held; ++e) sizes.push_back((int64_t) bytes_of(l));
    require(cache.open_sized(sizes, layers, experts, err), err);
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < held; ++e) {
            const int32_t slot = cache.admit(l, e);
            require(slot >= 0 && cache.fill_slot_blocking(slot, src.blob(l, e), err, (int64_t) bytes_of(l)), "cache fill " + err);
        }
    src.set_spares(2 * per_size);   // a size's share is its layers' share, at least per_size
    require(src.pin_cache_complement(cache, err, false, {}, -1, 0), err);   // no headroom, as in homes(): a cap may be small

    // the arena: two sizes, a place each for eight victims, none of a size for another size's blob
    const std::vector<FileExpertSource::SpareCount> empty = src.spare_counts({});
    require(empty.size() == 2 && empty[0].bytes == blob0 && empty[1].bytes == blob1, "the arena's two sizes");
    require(empty[0].places == per_size && empty[1].places == per_size && empty[0].free == per_size && empty[1].free == per_size,
            "eight free places of each size");
    uint64_t off = 1;
    uint8_t* place = src.spare_take(0, off);
    require(place != nullptr && off != 1, "a place of the first size");
    const std::vector<uint8_t> bytes5(src.blob(0, 5), src.blob(0, 5) + blob0);
    std::copy(bytes5.begin(), bytes5.end(), place);
    require(!src.spare_release_at(0, 5, off), "a place not landed yet is nobody's to free");
    require(src.spare_land(0, 5, off) && src.blob(0, 5) == place, "landed: the expert reads its place");
    require(!src.spare_release_at(0, 6, off) && !src.spare_release_at(1, 5, off) && !src.spare_release_at(0, 5, off + 8) &&
                src.has_resident(0, 5), "another expert, or another offset: refused, the place stays held");
    require(src.spare_release_at(0, 5, off) && !src.has_resident(0, 5) && src.spares_free() == 2 * per_size,
            "the expert that holds it frees it");

    // turnover past the pool: every place of the first size is taken, landed with its expert's bytes, given back, and
    // taken again - the same places again, never a ninth (the victims are the cache's own experts: they hold no place)
    std::vector<uint64_t> first;
    for (int round = 0; round < 3; ++round) {
        std::vector<uint64_t> seen;
        for (int64_t k = 0; k < per_size; ++k) {
            uint64_t at = 0;
            uint8_t* room = src.spare_take(0, at);
            require(room != nullptr, "every place of the size is free again");
            seen.push_back(at);
            const int32_t e = (int32_t) k;
            const std::vector<uint8_t> file_bytes(src.blob(0, e), src.blob(0, e) + blob0);
            std::copy(file_bytes.begin(), file_bytes.end(), room);
            require(src.spare_land(0, e, at) && src.blob(0, e) == room, "landed: the expert reads the place it was given");
            require(std::equal(file_bytes.begin(), file_bytes.end(), room), "the place holds its expert's bytes");
        }
        uint64_t none = 0, other = 0;
        require(src.spare_take(0, none) == nullptr && src.spare_take(1, other) != nullptr,
                "the size's places are gone; the other size keeps its own");
        src.spare_return(1, other);
        for (int64_t k = 0; k < per_size; ++k)
            require(src.spare_release_at(0, (int32_t) k, seen[(size_t) k]), "given back by the expert that holds it");
        std::sort(seen.begin(), seen.end());
        if (round == 0) first = seen;
        else require(seen == first, "the same places turn up again");
    }
    require(src.spares_free() == 2 * per_size, "every place is spare again");

    // a home of another kind is not the arena's to free, and its empty region goes back whole
    {
        std::vector<uint8_t*> room;
        require(src.homes_take({{0, 9}}, err, room) && room.size() == 1, "a home: " + err);
        std::copy(src.blob(0, 9), src.blob(0, 9) + blob0, room[0]);
        src.homes_commit();
        require(src.has_resident(0, 9) && !src.spare_release_at(0, 9, src.place_of(0, 9)) && src.has_resident(0, 9),
                "a home region's place is refused");
        require(!src.spare_arena_place(src.place_of(0, 9)), "a home region's place is no place of the arena");
        require(src.home_release(0, 9) && src.homes_reclaim() > 0 && src.spares_free() == 2 * per_size, "the home goes back its own way");
    }

    // a real tier's handoff, on a second device when there is one
    int devices = 0;
    require(cudaGetDeviceCount(&devices) == cudaSuccess, "cudaGetDeviceCount");
    if (devices < 2) {
        std::puts("one CUDA device: the tier's handoff is not exercised");
    } else {
    // opened as the engine opens a tier (its streams and events; a plain share's tier has no refill event): four
    // experts in slots 0-3, two spare slots after them
    PeerExperts tier;
    require(tier.prepare(1, src, layers, experts, 2560, 640, err), err);
    require(tier.fill({{0, 10}, {0, 11}, {0, 14}, {0, 12}}, err, true, {(int64_t) blob0, (int64_t) blob0}), err);
    tier.set_exclusive(&src);
    const auto in_spare = [&](int32_t slot) {   // how many times the tier lists a slot as spare
        return (size_t) std::count(tier.free_slots().begin(), tier.free_slots().end(), slot);
    };
    const auto owns_slot = [&](int32_t expert) {
        const int32_t slot = tier.residency()[expert];
        require(slot >= 0 && in_spare(slot) == 0, "the promoted expert holds a slot that is not spare");
        return slot;
    };
    // the round's eviction: the victim's slot copied into a place, which is then its home (the victims are the
    // cache's own experts: they hold no place before)
    const auto home = [&](int32_t e) -> uint64_t {
        uint64_t at = 0;
        uint8_t* room = src.spare_take(0, at);
        require(room != nullptr, "a place for the victim");
        std::copy(src.blob(0, e), src.blob(0, e) + blob0, room);
        require(src.spare_land(0, e, at), "the victim is homed");
        return at;
    };
    // a victim the tier does not hold: its refill is queued into the promoted expert's slot, and its place is free
    // once the copy is proven
    (void) home(13);
    const int64_t homed = src.spares_free();
    const int32_t slot10 = owns_slot(10);
    const std::vector<uint8_t> victim13(src.blob(0, 13), src.blob(0, 13) + blob0);
    require(tier.reassign(0, 10, 0, 13, src.blob(0, 13), err) == Reassign::queued && tier.has_pending(), "queued: " + err);
    require(!tier.has(0, 10) && !tier.has(0, 13) && src.has_resident(0, 13) && src.spares_free() == homed,
            "queued: nothing is published yet, the place is held");
    tier.apply_pending(true);
    require(tier.has(0, 13) && tier.holds_quiet(0, 13) && !src.has_resident(0, 13) && src.spares_free() == homed + 1 &&
                in_spare(slot10) == 0, "proven: the victim is the tier's, in that slot, its place free");
    std::vector<uint8_t> landed((size_t) blob0);
    {
        const OnDevice on(1);
        require(cudaMemcpy(landed.data(), tier.cache().device_slot(slot10), (size_t) blob0, cudaMemcpyDeviceToHost) == cudaSuccess,
                "the tier's slot could not be read back");
    }
    require(landed == victim13, "the tier's slot holds the victim's bytes");
    // a copy being taken out of its slot is no stand-in for a place; the reassignment that takes the slot ends the
    // hold and lists the slot as spare exactly once
    tier.hold(0, 13);
    require(!tier.holds_quiet(0, 13) && tier.has(0, 13), "a copy being taken out of its slot does not stand in for a place");
    require(tier.reassign(0, 13, 0, 17, nullptr, err) == Reassign::kept && !tier.has(0, 13) && in_spare(slot10) == 1,
            "the reassignment takes the slot: spare exactly once");
    // landed again the way the engine lands an expert: in a spare, which stops being one; only a hold that stayed
    // would keep it from standing in for a place
    int64_t moved = 0;
    require(tier.exclusive_place({{-1, 13}}, moved, err) && moved == 1, "the expert lands again: " + err);
    const int32_t slot13 = tier.residency()[13];
    require(slot13 >= 0 && slot13 != slot10 && in_spare(slot13) == 0 && tier.holds_quiet(0, 13),
            "landed in a spare that is no longer spare; the hold ended with the reassignment");
    size_t spares = tier.free_slots().size();
    // a victim the tier held all along: nothing is queued, the promoted expert's slot is spare exactly once, and
    // the place stays with the caller to give back
    const uint64_t at14 = home(14);
    const int32_t slot11 = owns_slot(11);
    require(tier.reassign(0, 11, 0, 14, src.blob(0, 14), err) == Reassign::duplicate && !tier.has_pending(), "duplicate: " + err);
    require(!tier.has(0, 11) && tier.has(0, 14) && tier.holds_quiet(0, 14) && src.has_resident(0, 14) &&
                in_spare(slot11) == 1 && tier.free_slots().size() == spares + 1,
            "duplicate: the copy the tier held stands, the place is still held, the slot is spare once");
    require(src.spare_release_at(0, 14, at14) && !src.has_resident(0, 14), "the caller gives the place back");
    // nothing to land from, and a promoted expert the tier does not hold: nothing is queued, the place stays
    ++spares;
    const uint64_t at15 = home(15);
    const int32_t slot12 = owns_slot(12);
    require(tier.reassign(0, 12, 0, 15, nullptr, err) == Reassign::kept && !tier.has_pending() && !tier.has(0, 12) &&
                !tier.has(0, 15) && src.has_resident(0, 15) && in_spare(slot12) == 1 &&
                tier.free_slots().size() == spares + 1,
            "kept: no bytes to land from, the place stays, the slot is spare once");
    ++spares;
    require(tier.reassign(0, 16, 0, 15, src.blob(0, 15), err) == Reassign::kept && !tier.has_pending() && !tier.has(0, 16) &&
                !tier.has(0, 15) && src.has_resident(0, 15) && tier.free_slots().size() == spares,
            "kept: no slot to land in, the place stays");
    require(src.spare_release_at(0, 15, at15), "and its place goes back the same way");
    tier.close();
    }

    // the counts by what a place holds, its expert's bytes in it: free, RAM's only copy, and a copy a GPU holds too.
    // The places are taken first: a take takes any free place outside the home regions, so the copy an expert of the
    // complement gives up afterwards (no arena place) would have been one of them
    const uint64_t complement_place = src.place_of(1, 60);   // an expert of the complement proper: no arena place
    uint64_t a0 = 0, a1 = 0, a2 = 0;
    uint8_t* r0 = src.spare_take(0, a0);
    uint8_t* r1 = src.spare_take(1, a1);
    uint8_t* r2 = src.spare_take(1, a2);
    require(r0 != nullptr && r1 != nullptr && r2 != nullptr && a1 != a2, "three places");
    require(src.spare_release(1, 60) && !src.has_resident(1, 60), "an expert of the complement gives its copy up");
    std::copy(src.blob(0, 10), src.blob(0, 10) + blob0, r0);   // experts the GPU cache holds: copies too many
    std::copy(src.blob(1, 10), src.blob(1, 10) + blob1, r1);
    std::copy(src.blob(1, 60), src.blob(1, 60) + blob1, r2);   // an expert no GPU holds: RAM's only copy
    require(src.spare_land(0, 10, a0) && src.spare_land(1, 10, a1) && src.spare_land(1, 60, a2) &&
                !src.spare_arena_place(complement_place), "landed; the complement proper is no arena place");
    require(src.spare_arena_place(a0) && src.spare_arena_place(a2) && src.spare_arena_place(src.spare_first_offset()) &&
                !src.spare_arena_place(src.spare_first_offset() - 1) && !src.spare_arena_place(src.spare_end_offset()) &&
                !src.spare_arena_place(~0ull), "the arena is [first, end): a place of it, yes; "
                "the complement's last byte, the end and no place, no");
    const std::vector<FileExpertSource::SpareCount> now = src.spare_counts([held](int32_t, int32_t e) { return e < held; });
    require(now.size() == 2 && now[0].places == per_size && now[1].places == per_size, "the arena's two sizes");
    require(now[0].free == per_size - 1 && now[0].backed == 1 && now[0].ram_only == 0 &&
                now[1].free == per_size - 2 && now[1].backed == 1 && now[1].ram_only == 1, "the arena's places by what they hold");
    require(src.spare_release_at(0, 10, a0) && src.spare_release_at(1, 10, a1) && src.spare_release_at(1, 60, a2), "all three given back");
    require(src.spares_free() == 2 * per_size + 1, "every arena place is spare, and so is the freed place of the complement proper");
    return 0;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    try {
        int rc = homes();
        if (rc == 0) rc = places();
        if (rc == 0) std::puts("file_expert_homes_test: PASS");
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "file_expert_homes_test: %s\n", e.what());
        return 1;
    }
}
