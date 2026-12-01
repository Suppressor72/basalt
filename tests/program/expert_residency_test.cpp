// tests/program/expert_residency_test.cpp - a preservation's walk over the tiers, on a model of them (CPU only).
// The elastic KV, a prompt loan and the image encoder give the experts whose main-card slots they take a copy on a
// tier first. Through the same walk the engine calls: the fastest tier goes first and what it leaves goes to the
// next; a sleeping tier is passed over; a copy failure is waited for before the caller hears of it; and no tier
// forgets a copy for a caller that is not at a quiet point.  The second walk gives the places a skipped handoff
// left back: once a GPU holds the expert, and not while the only copy may be the place.
#include "models/qwen4exp/serve/expert_residency.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using basalt::models::qwen4exp::serve::Preserve;
using basalt::models::qwen4exp::serve::preserve_on_tiers;
using basalt::models::qwen4exp::serve::swap_frees_place;
using basalt::models::qwen4exp::serve::SparePlace;
using basalt::models::qwen4exp::serve::return_spare_places;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

bool has(const std::vector<int32_t>& v, int32_t x) { return std::find(v.begin(), v.end(), x) != v.end(); }

// A model of a tier: its spare slots, the experts it holds, the copies of them the main card holds too, and the
// failure it is told to hit on one of its landings.
struct Tier {
    double link_gbps = 0;
    bool awake_ = true;
    int spares = 0;                      // free slots
    std::vector<int32_t> holds;          // the experts in its slots
    std::vector<int32_t> copies;         // of `holds`: the ones the main card holds too (a quiet point may forget them)
    int fail_on_land = 0;                // the land call (counted from 1) that fails; 0: none
    int queued_before_fail = 0;          // ... with this many of its copies already queued
    bool fail_at_sync = false;           // ... and they never finish (the drain fails too)
    int in_flight = 0;                   // copies a failed land left reading the main card
    bool broken_ = false;                // its stream reported an error: every wait on it fails
    bool never_finishes_ = false;        // its copies run past any deadline
    int lands = 0, drains = 0, forgets = 0;
    std::vector<int32_t> forgotten, protect_seen, want_seen;
    int64_t needed_seen = 0;
    std::vector<int32_t> busy;            // of `holds`: the experts whose slot something in flight touches

    bool awake() const { return awake_; }
    bool land(const std::vector<int32_t>& experts, std::vector<int32_t>& landed, std::string& err) {
        landed.clear();
        if (++lands == fail_on_land) {
            in_flight = (int) std::min<size_t>({(size_t) queued_before_fail, experts.size(), (size_t) spares});
            broken_ = broken_ || fail_at_sync;
            err = fail_at_sync ? "peer experts: zero-RAM landing: a sync error" : "peer experts: zero-RAM landing: an enqueue error";
            return false;
        }
        for (const int32_t x : experts) {   // what the engine's tier does: a free slot each, in the order given
            if (spares == 0) break;
            if (has(holds, x)) continue;    // already here: kept, and not reported
            holds.push_back(x);
            landed.push_back(x);            // the main card still holds it at this point: its copy is a duplicate
            copies.push_back(x);            // until the caller takes the slots
            --spares;
        }
        return true;
    }
    int drain(std::string& err) {
        ++drains;
        if (broken_) { err = "peer experts: reading experts: a sync error"; return -1; }   // the stream's error is sticky
        if (never_finishes_) return 0;
        in_flight = 0;
        return 1;
    }
    int64_t forget_copies(const std::vector<int32_t>& protect, const std::vector<int32_t>& want, int64_t needed) {
        ++forgets;
        protect_seen = protect;
        want_seen = want;
        needed_seen = needed;
        int64_t n = 0;
        for (size_t i = 0; i < copies.size() && n < needed;) {
            const int32_t x = copies[i];
            if (has(protect, x)) { ++i; continue; }
            copies.erase(copies.begin() + (ptrdiff_t) i);
            holds.erase(std::find(holds.begin(), holds.end(), x));
            forgotten.push_back(x);
            ++spares;
            ++n;
        }
        return n;
    }
    bool holds_quiet(int64_t, int32_t expert) const { return has(holds, expert) && !has(busy, expert); }
};

// one walk over `tiers`: `want` comes back as what was left to the caller
struct Outcome { Preserve result; bool untrusted; };
Outcome walk(std::vector<Tier>& tiers, std::vector<int32_t>& want, const std::vector<int32_t>* quiet) {
    std::atomic<bool> untrusted{false};
    std::string err;
    const Preserve r = preserve_on_tiers(tiers, want, quiet, untrusted, "test", err);
    return {r, untrusted.load()};
}

std::vector<int32_t> list(std::initializer_list<int32_t> xs) { return xs; }
}  // namespace

int main() {
    // every landing is logged, and the random section has thousands: the log goes nowhere for this run
#if defined(_MSC_VER)
    FILE* nowhere = nullptr;
    if (freopen_s(&nowhere, "NUL", "w", stderr) != 0) return 2;   // nowhere to send it: say so, loudly
#elif !defined(_WIN32)
    if (std::freopen("/dev/null", "w", stderr) == nullptr) return 2;
#endif

    // the fastest link first, equal links in tier order; what one tier leaves goes to the next; nothing is left over
    {
        std::vector<Tier> t(3);
        t[0].link_gbps = 10; t[0].spares = 1;
        t[1].link_gbps = 30; t[1].spares = 2;
        t[2].link_gbps = 30; t[2].spares = 4;
        std::vector<int32_t> want = {5, 6, 7, 8, 9, 10, 11};
        const Outcome o = walk(t, want, nullptr);
        check(o.result == Preserve::done && !o.untrusted, "every expert found a tier: done, the runtime trusted");
        check(t[1].holds == list({5, 6}), "the faster tier is asked first");
        check(t[2].holds == list({7, 8, 9, 10}), "the next tier of the same speed takes what is left");
        check(t[0].holds == list({11}), "the slowest tier comes last");
        check(want.empty(), "an expert a tier took is not left over");
    }
    // no room anywhere: everything is left to the caller, and nothing is forgotten
    {
        std::vector<Tier> t(2);
        t[0].link_gbps = 20; t[0].copies = {40, 41, 42}; t[0].holds = {40, 41, 42};   // copies it COULD forget
        t[1].link_gbps = 10;
        std::vector<int32_t> want = {1, 2, 3};
        const Outcome o = walk(t, want, nullptr);
        check(o.result == Preserve::done && want == list({1, 2, 3}), "no spare slot anywhere: done, all left");
        check(t[0].forgets == 0 && t[1].forgets == 0, "not at a quiet point: no tier forgets a copy");
        check(t[0].holds == list({40, 41, 42}) && t[1].holds.empty(), "and nothing moved");
    }
    // a sleeping tier is passed over without being asked
    {
        std::vector<Tier> t(2);
        t[0].link_gbps = 30; t[0].awake_ = false; t[0].spares = 9;
        t[1].link_gbps = 10; t[1].spares = 9;
        std::vector<int32_t> want = {4, 8};
        const Outcome o = walk(t, want, nullptr);
        check(o.result == Preserve::done && t[0].lands == 0 && t[0].drains == 0 && t[0].forgets == 0, "a sleeping tier is not asked");
        check(t[1].holds == list({4, 8}) && want.empty(), "the next tier takes everything");
    }
    // a tier that already holds an expert keeps it and does not report it: it stays with the caller's list
    {
        std::vector<Tier> t(2);
        t[0].link_gbps = 30; t[0].spares = 3; t[0].holds = {5};
        t[1].link_gbps = 10; t[1].spares = 3;
        std::vector<int32_t> want = {5, 6};
        const Outcome o = walk(t, want, nullptr);
        check(o.result == Preserve::done && t[0].holds == list({5, 6}) && t[0].lands == 1, "the first tier takes the other one only");
        check(t[1].holds == list({5}) && want.empty(), "the one it held already is left for the next tier");
    }
    // at a quiet point a full tier forgets copies outside the region, then lands; what it frees is what it takes
    {
        std::vector<Tier> t(2);
        t[0].link_gbps = 30; t[0].copies = {30}; t[0].holds = {30};   // one copy the main card holds again
        t[1].link_gbps = 10; t[1].spares = 1;
        const std::vector<int32_t> region = {20, 21, 22, 23, 24};
        std::vector<int32_t> want = {20, 21, 22, 23, 24};
        const Outcome o = walk(t, want, &region);
        check(o.result == Preserve::done && t[0].forgets == 1 && t[0].lands == 2, "a full tier forgets, then lands again");
        check(t[0].forgotten == list({30}) && t[0].needed_seen == 5 && t[0].want_seen == region, "it is asked for as many slots as experts are wanted");
        check(t[0].holds == list({20}) && t[1].holds == list({21}), "the freed slot takes one, the next tier one");
        check(want == list({22, 23, 24}), "the rest is left to the caller");
    }
    // the region has to be the WHOLE region: while the walk runs the main card still holds what it is landing, so
    // a retry behind a region that leaves them out would forget the walk's own landings of the first try - the
    // walk refuses such a region before anything lands
    {
        std::vector<Tier> t(1);
        t[0].link_gbps = 30; t[0].spares = 2;
        const std::vector<int32_t> partial = {24};
        std::vector<int32_t> want = {20, 21, 22, 23, 24};
        std::string err;
        std::atomic<bool> untrusted{false};
        const Preserve r = preserve_on_tiers(t, want, &partial, untrusted, "test", err);
        check(r == Preserve::failed && t[0].lands == 0 && t[0].holds.empty() && !untrusted.load(), "a region without every wanted expert is refused, nothing lands");
        check(want == list({20, 21, 22, 23, 24}) && !err.empty(), "the caller gets its whole list back, and the reason");
        std::vector<Tier> u(1);
        u[0].link_gbps = 30; u[0].spares = 2;
        const std::vector<int32_t> whole = {20, 21, 22, 23, 24};
        std::vector<int32_t> left = {20, 21, 22, 23, 24};
        walk(u, left, &whole);
        check(u[0].holds == list({20, 21}) && u[0].forgotten.empty(), "the whole region: they survive the retry");
    }
    // the wanted list is no region: the walk takes its own landings out of it
    {
        std::vector<Tier> t(1);
        t[0].spares = 4;
        std::vector<int32_t> want = {20, 21, 22};
        std::string err;
        std::atomic<bool> untrusted{false};
        const Preserve r = preserve_on_tiers(t, want, &want, untrusted, "test", err);
        check(r == Preserve::failed && t[0].lands == 0 && !err.empty(), "the wanted list as the quiet region is refused before anything lands");
        std::vector<Tier> v(1);
        v[0].spares = 2;
        std::vector<int32_t> left = {20, 21, 22};
        const std::vector<int32_t> unsorted = {22, 20, 21};
        const Outcome o = walk(v, left, &unsorted);
        check(o.result == Preserve::failed && v[0].lands == 0, "a region out of index order is refused too (its check needs the order)");
        std::vector<Tier> w(1);
        w[0].spares = 2;
        std::vector<int32_t> left2 = {1};
        const std::vector<int32_t> swapped = {1, 3, 2};
        const Outcome o2 = walk(w, left2, &swapped);
        check(o2.result == Preserve::failed && w[0].lands == 0, "an order that happens to pass the subset test is still refused");
    }
    // nothing to forget that fits: one ask, and the next tier gets its chance
    {
        std::vector<Tier> t(2);
        t[0].link_gbps = 30;
        t[1].link_gbps = 10; t[1].spares = 3;
        std::vector<int32_t> want = {1, 2};
        const std::vector<int32_t> region = {1, 2};
        const Outcome o = walk(t, want, &region);
        check(o.result == Preserve::done && t[0].lands == 1 && t[0].forgets == 1, "a tier with nothing to forget is asked once");
        check(t[1].holds == list({1, 2}), "the next tier takes them");
    }
    // each expert once in the list: a repeated entry takes one slot and is left once
    {
        std::vector<Tier> t(1);
        t[0].spares = 1;
        std::vector<int32_t> want = {7, 8, 7};
        const Outcome o = walk(t, want, nullptr);
        check(o.result == Preserve::done && t[0].holds == list({7}) && t[0].spares == 0 && want == list({8}), "a repeated expert lands once");
    }
    // a copy fails to enqueue after a first one was queued: the tier is waited for, earlier landings stand
    {
        std::vector<Tier> t(3);
        t[0].link_gbps = 30; t[0].spares = 2;      // lands 2
        t[1].link_gbps = 20; t[1].spares = 9; t[1].fail_on_land = 1; t[1].queued_before_fail = 2;
        t[2].link_gbps = 10; t[2].spares = 9;
        std::vector<int32_t> want = {0, 1, 2, 3, 4};
        const Outcome o = walk(t, want, nullptr);
        check(o.result == Preserve::failed && !o.untrusted, "a copy failure is the caller's to decide: the runtime trusted");
        check(t[1].drains == 1 && t[1].in_flight == 0, "the copies the failing tier had queued are waited for first");
        check(t[0].holds == list({0, 1}) && want == list({2, 3, 4}), "what earlier tiers took is not left over");
        check(t[1].holds.empty() && t[2].lands == 0, "the failing tier published nothing, and no tier after it is asked");
    }
    // the failing tier's copies do not finish: the runtime cannot be trusted
    {
        std::vector<Tier> t(2);
        t[0].link_gbps = 20; t[0].fail_on_land = 1; t[0].fail_at_sync = true; t[0].queued_before_fail = 3;
        t[1].link_gbps = 10; t[1].spares = 9;
        std::vector<int32_t> want = {7};
        const Outcome o = walk(t, want, nullptr);
        check(o.result == Preserve::stuck && o.untrusted, "a tier that would not drain leaves the runtime untrusted");
        check(want == list({7}) && t[1].lands == 0, "the walk stops there");
    }
    // the failing tier's copies do not finish in time: the failure is not held back, and the runtime is untrusted
    {
        std::vector<Tier> t(1);
        t[0].spares = 3; t[0].fail_on_land = 1; t[0].queued_before_fail = 2; t[0].never_finishes_ = true;
        std::vector<int32_t> want = {7, 8};
        const Outcome o = walk(t, want, nullptr);
        check(o.result == Preserve::stuck && o.untrusted, "copies that do not finish in time leave the runtime untrusted");
        check(t[0].drains == 1 && want == list({7, 8}), "the walk comes back with nothing landed");
    }
    // a quiet point changes nothing about failures: the wait still comes first
    {
        std::vector<Tier> t(1);
        t[0].link_gbps = 5; t[0].copies = {50}; t[0].holds = {50}; t[0].fail_on_land = 2; t[0].queued_before_fail = 3;   // no slot, then a failure behind a freed one
        std::vector<int32_t> want = {3, 4, 5};
        const std::vector<int32_t> region = {3, 4, 5};
        const Outcome o = walk(t, want, &region);
        check(o.result == Preserve::failed && t[0].forgets == 1 && t[0].drains == 1 && t[0].in_flight == 0, "a failure on the second try is waited for too");
    }

    // An arriving expert's RAM place goes back when it came from RAM and either a place was taken for the expert it
    // displaced or its own is one of the swap arena's; from a tier there is none to give, and a place of another kind
    // stays when nothing was taken
    check(!swap_frees_place(true, true, true) && !swap_frees_place(true, false, true), "from a tier: no place to free, whatever else");
    check(swap_frees_place(false, true, false) && swap_frees_place(false, true, true), "a place taken for the displaced expert: freed, of any kind");
    check(swap_frees_place(false, false, true), "nothing taken, a place of the swap arena: freed");
    check(!swap_frees_place(false, false, false), "nothing taken, a place of another kind: kept");

    // The places a skipped handoff left (the header's second walk): a victim a GPU holds again gives its place back,
    // once; one whose place may be its only copy keeps it until a GPU holds it; a stale entry frees nothing
    {
        constexpr int64_t n_expert = 16;
        std::vector<Tier> t(2);
        t[0].link_gbps = 30; t[0].holds = {7, 8};
        t[1].link_gbps = 10; t[1].holds = {9};
        t[1].busy = {9};                     // something in flight touches the slot of 9
        std::vector<int32_t> res(2 * (size_t) n_expert, -1);
        res[5] = 3;                          // back on the main card
        std::vector<SparePlace> places = {{0, 7, 100}, {0, 9, 116}, {0, 10, 132}, {0, 5, 84}, {0, 7, 4096}};
        std::vector<SparePlace> kept;
        std::vector<uint64_t> gone;          // the offsets given back, in order
        const auto release = [&](int32_t, int32_t, uint64_t off) {
            if (off == 4096) return false;   // a place the expert no longer holds: not this call's to free
            gone.push_back(off);
            return true;
        };
        size_t freed = return_spare_places(t, places, res.data(), n_expert, kept, release);
        check(freed == 2 && gone == std::vector<uint64_t>({100, 84}),
              "a victim its tier holds quietly, and one back on the main card, give their places back");
        check(kept.size() == 2 && kept[0].off == 116 && kept[1].off == 132,
              "a slot something touches, and a place that may be the only copy, are kept");
        t[1].busy.clear();
        freed = return_spare_places(t, kept, res.data(), n_expert, places, release);
        check(freed == 1 && places.size() == 1 && places[0].off == 132, "once nothing touches the slot, its expert gives its place back");
        t[0].holds.push_back(10);
        t[0].awake_ = false;                 // the only copy is on a sleeping tier
        freed = return_spare_places(t, places, res.data(), n_expert, kept, release);
        check(freed == 0 && kept.size() == 1, "a copy on a sleeping tier does not stand in for the place");
        t[0].awake_ = true;
        freed = return_spare_places(t, kept, res.data(), n_expert, places, release);
        check(freed == 1 && places.empty() && gone.size() == 4, "awake, it does; nothing is left");
    }
    // The second walk at random too: a place goes back at most once, and only while a GPU holds its expert; what
    // cannot go back is kept, in order
    {
        constexpr int64_t n_expert = 12;
        uint64_t rng = 0x87654321;
        auto next = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        const auto same = [](const SparePlace& a, const SparePlace& b) {
            return a.layer == b.layer && a.expert == b.expert && a.off == b.off;
        };
        const auto all_same = [&](const std::vector<SparePlace>& a, const std::vector<SparePlace>& b) {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i)
                if (!same(a[i], b[i])) return false;
            return true;
        };
        int with_kept = 0;
        for (int trial = 0; trial < 3000; ++trial) {
            const size_t nt = 1 + next() % 3;
            std::vector<Tier> t(nt);
            for (Tier& k : t) {
                k.awake_ = next() % 5 != 0;
                for (int d = (int) (next() % 6); d > 0; --d) {
                    const int32_t x = (int32_t) (next() % n_expert);
                    if (!has(k.holds, x)) k.holds.push_back(x);
                }
                k.busy = k.holds;
                for (int32_t& x : k.busy)
                    if (next() % 2) x = -1;
            }
            std::vector<int32_t> res((size_t) n_expert, -1);
            for (int64_t e = 0; e < n_expert; ++e)
                if (next() % 4 == 0) res[(size_t) e] = (int32_t) e;
            std::vector<SparePlace> places, done, kept;
            for (int k = 0; k < 6; ++k) places.push_back({0, (int32_t) (next() % n_expert), 16 + next() % 5});
            const size_t freed = return_spare_places(t, places, res.data(), n_expert, kept, [&](int32_t l, int32_t e, uint64_t off) {
                const SparePlace p{l, e, off};
                const bool mine = std::none_of(done.begin(), done.end(), [&](const SparePlace& q) { return same(p, q); });
                if (mine) done.push_back(p);
                return mine;                 // the expert holds that place still
            });
            std::vector<SparePlace> want_kept, want_done;
            for (const SparePlace& p : places) {
                bool held = res[(size_t) p.expert] >= 0;
                for (size_t k = 0; !held && k < nt; ++k)
                    held = t[k].awake() && has(t[k].holds, p.expert) && !has(t[k].busy, p.expert);
                if (!held) want_kept.push_back(p);
                else if (std::none_of(want_done.begin(), want_done.end(), [&](const SparePlace& q) { return same(p, q); }))
                    want_done.push_back(p);
            }
            if (freed != done.size() || !all_same(kept, want_kept) || !all_same(done, want_done)) {
                std::printf("FAIL trial %d: %zu places, %zu freed, %zu kept\n", trial, places.size(), freed, kept.size());
                return 1;
            }
            if (!kept.empty()) ++with_kept;
        }
        check(with_kept > 0, "the random walks keep places whose expert no GPU holds");
    }

    // The model, at random: after any walk every wanted expert is either left to the caller or held by exactly one
    // tier, no tier holds more than its spares and what it forgot, and forgetting happens only at a quiet point.
    {
        uint64_t rng = 0x1234abcd;
        auto next = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        int stuck = 0, failed = 0, done = 0, forgotten_walks = 0;
        for (int trial = 0; trial < 4000; ++trial) {
            const size_t nt = 1 + next() % 4;
            std::vector<Tier> t(nt);
            std::vector<int> spares0(nt), held0(nt);
            std::vector<std::vector<int32_t>> before(nt);
            for (size_t k = 0; k < nt; ++k) {
                t[k].link_gbps = (double) (next() % 3);
                t[k].awake_ = next() % 8 != 0;
                spares0[k] = (int) (next() % 5);
                t[k].spares = spares0[k];
                for (int d = (int) (next() % 3); d > 0; --d) {   // copies the main card holds again
                    const int32_t x = (int32_t) (next() % 60);
                    if (!has(t[k].holds, x)) { t[k].holds.push_back(x); t[k].copies.push_back(x); }
                }
                before[k] = t[k].holds;
                held0[k] = (int) t[k].holds.size();
            }
            const bool failing = next() % 3 == 0;
            if (failing) {
                const size_t k = next() % nt;
                t[k].fail_on_land = 1 + (int) (next() % 2);
                t[k].queued_before_fail = (int) (next() % 4);
                t[k].fail_at_sync = next() % 4 == 0;
                t[k].never_finishes_ = next() % 5 == 0;
            }
            std::vector<int32_t> want;
            for (int k = 0; k < 12; ++k) want.push_back(100 + (int32_t) (next() % 40));
            std::sort(want.begin(), want.end());
            want.erase(std::unique(want.begin(), want.end()), want.end());
            const size_t count = 1 + next() % 8;
            if (want.size() > count) want.resize(count);
            if (next() % 5 == 0) want.push_back(want.front());   // a repeated entry now and then
            std::vector<int32_t> once = want;                    // the list as the walk takes it: sorted, each once
            std::sort(once.begin(), once.end());
            once.erase(std::unique(once.begin(), once.end()), once.end());
            std::vector<int32_t> left = once;
            std::vector<int32_t> region = once;                  // the caller's region: what it wants, in order, and one more
            region.push_back(999);
            const bool quiet = next() % 2 == 0;
            const Outcome o = walk(t, left, quiet ? &region : nullptr);
            if (o.result == Preserve::done) ++done;
            else if (o.result == Preserve::failed) ++failed;
            else ++stuck;
            bool ok = o.untrusted == (o.result == Preserve::stuck);
            int forgotten = 0;
            for (size_t k = 0; k < nt && ok; ++k) {
                forgotten += (int) t[k].forgotten.size();
                ok = (int) t[k].holds.size() <= held0[k] + spares0[k];   // a slot held one expert before or was a spare: forgetting only swaps
                ok = ok && (quiet || t[k].forgets == 0);
                if (!t[k].awake_) ok = ok && t[k].lands == 0 && t[k].forgets == 0;
                for (const int32_t x : t[k].forgotten) ok = ok && has(before[k], x);   // only a copy it held before
            }
            if (forgotten > 0) ++forgotten_walks;
            std::vector<int32_t> all = left;                     // left to the caller, or held: each wanted expert once
            for (const Tier& tk : t) all.insert(all.end(), tk.holds.begin(), tk.holds.end());
            std::sort(all.begin(), all.end());
            all.erase(std::remove_if(all.begin(), all.end(), [](int32_t x) { return x < 100; }), all.end());   // what a tier held before
            ok = ok && all.size() == once.size();
            for (size_t j = 0; ok && j < all.size(); ++j) ok = all[j] == once[j];
            if (!ok) {
                std::printf("FAIL trial %d: tiers %zu, want %zu, left %zu, result %d\n", trial, nt, want.size(), left.size(), (int) o.result);
                ++failures;
                return 1;
            }
        }
        check(forgotten_walks > 0 && stuck > 0 && failed > 0, "the random walks reach the forgotten copies and both failures");
    }

    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
