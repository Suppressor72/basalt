# Goal: zero RAM-resident experts under 3-GPU exclusive mode

## Context

Basalt engine serving Qwen3.8-Flash-Next UD-IQ4_XS on 3 GPUs (2x5090 + 4090, --gpu 1,2,0),
branch fix/two-stage-reservation-and-placement. Exclusive mode (--peer-exclusive
--resident-experts) is implemented and validated: all 24,576 experts (48 layers x 512)
are VRAM-resident across the three cards:

  - main 5090 cache: 10,016 slots (~22.9 GiB)
  - tier 1 (5090): 13,003 experts, ~29.8 GiB arena
  - tier 2 (4090): 1,557 experts (~3.5 GiB weights) + 6,424 open spare landing slots (17.2 GiB)

Despite every expert being in VRAM, FileExpertSource builds a 23.99 GiB page-locked "cache
complement" in RAM: full copies of all 14,560 experts NOT in the main cache (i.e. exactly the
tier-held ones). Plus 480 swap transit places (1.10 GiB). With kv-max-mib 8192 admission
control, KV-driven displacement is bounded (~2,900 experts max) and the 4090's 6,424 spare
slots absorb all of it, so the RAM complement is pure duplication in this configuration.

## Observed RAM-copy consumers (traced in source)

1. tiers.cpp:282 (QfnRuntime::adapt): swap-in copies source srcp->blob() (host) even when
   the expert is tier-held (the promoted case).
2. kv.cpp:166 (elastic KV refill): evicted slots refilled from srcp->blob() (host).
3. prompt.cpp refill_issue: lent slots refilled from srcp->blob() (host).
4. peer_experts.cpp:604 (PeerExperts::adapt, tier-internal): candidates gated on
   fsrc_->has_resident(); victims parked in RAM spare places via fsrc_->spare_take().

Decode never reads RAM (kind-1 RAM-stream only fires for experts nowhere in VRAM;
ram_served=0 in all measurements). Exclusive prefill already stages D2D from tiers
(PeerStage per device, run.hpp stage_for()).

## Plan

Piece 1 - D2D sourcing for refill sites:
  Add fill-from-peer paths (cudaMemcpyPeerAsync from the owning tier's slot_ptr, mirroring
  PeerExperts::fill_slot) and route:
  - tiers.cpp adapt swap-in: if any tier holds (layer,in), D2D from it; else host blob.
  - kv.cpp elastic refill: same.
  - prompt.cpp refill_issue (lent-slot refills): same.
  Requires a residency lookup across peer + xpeers (an any_tier_has(l,e) helper).

Piece 2 - tier-internal adapt without the complement:
  peer_experts.cpp: replace the fsrc_->has_resident(s.layer, s.in) gate with an
  alternative source-of-truth for "bytes available somewhere": tier self-residency for
  swap-ins is not the issue (the IN expert comes from the file source or another tier);
  the real dependency is victim parking (spare_take into RAM places). Under zero-RAM,
  adapt-driven victims should cascade into a lower tier's spare slots (the landing
  machinery in kv.cpp already does this pattern for KV-driven evictions) or be dropped
  from the tier (they remain on the main cache or file source).

Piece 3 - zero-complement mode:
  A mode where FileExpertSource allocates ONLY the 480 places (or fewer), no expert
  complement. Audit every complement_ready() branch in expert_source.cpp for behavior
  under an empty complement: blob() falls to mapped_blob (mmap -> OS cache -> SSD),
  which must now never be hit on the serving paths (pieces 1+2 guarantee it) but stays
  correct as a fallback.

## Validation gates

  - A: with complement still ON: ram_reads counter flat across bench + eviction probes
    (proves D2D paths took over); regression bench within noise of runV/runI baselines.
  - B: complement OFF: same benches; TTFT/decode within noise; zero SSD reads beyond
    one-time pack-header/PLE; engine stable under the 4x258K eviction probe.
  - Codex adversarial review before committing piece 3.

## Risks / open questions for review

  - complement_ready() branches: silent-wrong-answer risk if a path believes a RAM copy
    exists and reads garbage instead of falling back. List every such branch.
  - spare_take/has_resident used as a locking/parking protocol (kHasPlace sentinel in
    peer_experts.cpp adapt) - does removing RAM places race the evicting_/pending_ flow?
  - 4090 link is Gen3 x4 (~2.8 GB/s): tier-2-owned swap-ins become slower; acceptable
    for background adapt, but kv.cpp refill sits on the request path (elastic KV growth
    during admission). Should kv.cpp refill prefer tier-1 owner or accept the link?
  - Anything else that assumes complement_ready() implies "all non-main-cache experts
    are in RAM" (e.g. verify.cpp "first copied to a RAM home", cpu_warm.cpp)?

## Codex review outcome (2026-11-16) — 14 findings, 6 BLOCKERs; plan revised

Accepted and implemented in this revision:
- B1: complement also backs the prompt lend region + swap transit, not just tier copies. (Not
  "tier duplicates only" — my original claim was wrong.)
- B2: peer_take was gated OFF under exclusive (kv.cpp:187) — KV-displaced experts had NO tier
  landing in exclusive mode; RAM was their only home. Implemented: pre-shrink D2D landing pass
  (PeerExperts::exclusive_land_from_main) that copies displaced experts from their LIVE main-card
  slots into tier spares BEFORE xcache.shrink destroys them, fastest tier first.
- B3: refill_issue change alone is insufficient (loan preservation) — noted; loan slots' experts
  keep host copies via the lend region for now; full zero-RAM loans deferred to piece 3.
- B4: XSwap.promo only checked the primary peer — xpeers promotions skipped reassignment
  (victim stays RAM-parked, duplication). Fixed: promo = any-tier lookup.
- B5/B6: tier-internal adapt candidate gating + kHasPlace contract — deferred to piece 3 with the
  readiness-semantics split (needs the movement protocol first).
- M9: PeerStage is host-staged D2H->H2D, not raw P2P — correct; D2D here means cudaMemcpyPeerAsync
  via PeerExperts::copy_to, distinct from prefill staging. Noted for terminology.
- M13: kv refill on tier-2 owner crosses Gen3 x4 (~0.87 ms/expert) — accepted for now (background
  adapt path); the request-path regrow prefers high-usage picks which are usually tier-0 residents.
- M14: flat ram_reads is not sufficient proof — validation gate extended: output parity + engine
  stability + eviction probes + bounded RAM/spare occupancy, not just counters.

Piece status: piece 1 (D2D sourcing, 3 sites + promo fix + pre-shrink landing) DONE, validating.
Piece 2 (tier adapt without complement) pending. Piece 3 (zero-complement mode) pending, gated on
a second Codex pass per the review's recommendation.

## Codex review of piece 1 (commit 01ec1d6a) — 4 findings, all addressed

- B1 (BLOCKER): header decl of exclusive_land_from_main never committed — working tree masked it.
  FIXED: header included in this commit.
- B2 (BLOCKER): landing pass after move_routed_below could copy a tail slot whose CONTENTS are the
  hot expert while host_res maps the cold one there (move_routed_below updates tables but leaves
  stale weights in the tail) — publishing the cold expert with the hot one's weights. FIXED: the
  pre-shrink landing pass now requires !kv_keep_routed (the pass and move_routed_below are mutually
  exclusive; multi_gpu boots already disable move_routed_below, but this must not depend on config).
- M3: regrow's usable() rejected ALL tier residents, so with every expert on GPUs the refilled slots
  could never repopulate (stranded capacity), and D2D refills on adapt_stream were never synced
  (sync_queued waits stream 0). FIXED: exclusive tier residents are eligible picks (the D2D refill
  covers them); added the adapt_stream sync before residency publish.
- M4: promo still missed non-exclusive xpeers residents (owner lookup gated on peer_excl). FIXED:
  src_tier lookup now runs for any tier regardless of exclusivity; the XSwap owner field carries it
  (owner -1 still maps to the primary peer at advance).

Codex also cleared: nfree front-swap logic, duplicate-ID handling, device-0-as-main convention
(apply_gpus rewrites CUDA_VISIBLE_DEVICES), no double-run via peer_take, landed experts' host_res
clearing (decode checks main residency before tiers), refill_issue stream handling.

## Piece 2 — loan preservation (B3), delivered; B5/B6 analysis

The ram_reads climb traced to the PROMPT LOAN path, not tier adapt: lend() repurposes tail slots
into prompt buffers while the expert's only copy (main cache, no tier duplicate under exclusive)
survives solely in the RAM lend region. Fixed with the same D2D op as the KV path: the lend loop
now lands the about-to-be-lent experts into tier spares FIRST (exclusive_land_from_main, fastest
tier first); leftovers keep the RAM lend-region fallback (piece 3 removes it).

B5 (tier-internal adapt import gating): under full VRAM coverage the r0 view masks every tier
resident, so PeerExperts::adapt has no candidates by design - no code change needed for this
config; the has_resident gate remains for the RAM-present case. B6 (kHasPlace contract): RAM
places remain the victim-parking mechanism in this config; replaced only in piece 3 when the
complement goes away (then the 480 places stay as transit pads by set_spares, sized independently).

## Codex review of piece 2 (commit 325b4b40) — 3 findings, all addressed

- P1-1 (silent corruption): the lend landing could copy a tail slot whose contents were the HOT
  expert after move_routed_below's table swap (hot->retained, cold->tail, tail bytes stale).
  multi_gpu (the guard inside move_routed_below) is layer-split-only, so expert-tier boots (ours)
  DID run it in the prompt-loan path. FIXED: move_routed_below reports its moved count (new
  moved_out param); the lend landing requires mrb_moved == 0 (mutually exclusive with trades,
  matching the KV path's !kv_keep_routed guard).
- P1-2 (silent corruption): split.again retakes had host_res restored without refilling their
  slots (prompt scratch lives there); a second-tier landing would copy scratch and publish it as
  the expert. Also, experts already preserved on a tier were not filtered, burning spares on
  cross-tier duplicates. FIXED: retaken entries excluded + tier_of(l,e)<0 required to land.
- P2 (TTFT regression): per-expert cudaStreamSynchronize serialized ~530 host waits per landing
  batch (~57% TTFT regression measured: 26.7s vs ~17s at 92K). FIXED: reserve + enqueue the whole
  batch, ONE sync, then publish res_/free_/landed. Codex's caveat accepted: batching alone may not
  recover the full baseline (the added D2D preservation transfers are real bytes on the wire) —
  remeasure and attribute honestly.

Cleared by Codex: relayout ordering (relayout precedes the landing; no expert-byte overwrite),
RAM lend-region fallback survival (separate host arena, device writes can't touch it),
refill/publication ordering, p.dev<=0 guard, no promised-free-slot race with tier adapt.

## Piece 3 — zero-complement mode, implemented as coverage-conditional lend-off

Discovery: the zero-complement allocation path ALREADY EXISTS upstream ("a zero-size complement
with spares still wants its arena ... bytes == 0 used to clear the spares too" — expert_source.cpp
spare handling). The complement is zero-sized natively when (a) every expert is a GPU pair (full
VRAM coverage) and (b) the prompt lend region is off (lend_from = -1 kills the region whose RAM
backing is the complement's other half). So piece 3 needs no allocator change:

- resident_plan.cpp: after open_peer(true) builds the tier-resident union, if
  cache_fill_bytes + peer_only_bytes >= expert_total_bytes (full coverage), the lend region is
  dropped with a log line. The complement then allocates ONLY the 480 swap places (~1.1 GiB).
- Requires pieces 1+2 to be in place (they are): loan/KV preservation goes to tiers, refills
  source D2D, regrow accepts tier residents. The mmap fallback stays as the safety net.

Validation plan (gate B): boot, confirm "experts live in ... RAM 0.0" AND
"resident RAM: X.XX GiB" where X ~1.1 (places only), RSS delta ~-23 GiB; run the eviction probe
(2x deep prompts), confirm tier landings + healthy TTFT (batched sync should recover most of the
57% regression), output sanity, engine stability, ram_reads/file_reads near zero.

## TTFT chunk-size experiment (post fa284078) — lever exhausted, attribution final

Arms (same seeds, cold + warm, 3-GPU exclusive IQ4_XS zero-RAM):
- arm1 auto (32,768 ceiling): cold 70.8K = 23.1s; warm 94.3K = 26.7s
- arm2 --prefill 65536:       cold 70.8K = 21.7s; warm 94.3K = 23.2s
- chunk boundaries in BOTH arms: ~28-32K tokens per chunk

The flag did not change chunk size: the binding constraint is part_slots (the loan the main cache
can size ring buffers with — "within what the expert cache can lend", help.cpp:144). Under the
full RAM complement the lend region EXTENDED that loan ("the lent slots the RAM copy backs");
under zero-RAM the loan is cache-bound, so ~28-32K is this path's ceiling. Stream-all is already
active (chunks >= 6144 stream every distinct expert), so per-chunk tier streaming is inherent:
each chunk re-stages its distinct experts once.

Net: the steady-state ~4.4-5.0K t/s vs the old ~5.5K t/s is the intrinsic price of the tier
sources (4090 share at 2.8 GB/s) minus what the RAM complement used to carry. Options if it ever
matters: hybrid ranked complement (4-6 GiB, hottest streamed experts), or keep as-is (short
prompts unaffected; 23 GiB RAM freed; Q4_K_XL enabled). Config restored to auto prefill.

## Standard benchmark, zero-RAM exclusive (build 41068ee2)

Two arms (single-pass, 550W cap):
- runY (the LAN flag set: cold-tail + landing + exclusive + zero-RAM complement):
  tg conv 393 / struct 655 / prose 315; pp16384 2,094; pp65536 4,194
- runX (exclusive WITHOUT cold-tail/landing — a config error arm, kept as evidence):
  tg conv 170 / struct 462 / prose 172; pp16384 3,671; pp65536 5,656
  The spread layout put 4,494 experts on the 4090 (10.3 GiB): every decode hit there pays the
  2.8 GB/s link → decode -55%. Cold-tail + landing are REQUIRED for exclusive mode, not optional.
  Also surfaced: the loan-preservation refusal (P1-1 invariant) failed requests on this arm
  (no spares exist without --peer-landing); downgraded to warn + mmap fallback (the file always
  holds correct weights; failing a request for a bandwidth question was wrong).

vs runV baseline (non-exclusive, full complement): decode within noise (conv +2.3%, struct -4.7%,
prose -8.7% — prose's accept% also moved; speculative variance). DECODE IS NOT REGRESSED on the
standard flag set.

Prefill IS regressed: -52-56%. Attribution (from the counters): the baseline's speed was
RAM-speed H2D from the page-locked complement (~20 GB/s). Zero-RAM replaces it with tier
PeerStage staging; tier-1 (5090 P2P) is fine but tier-2 (4090, 2.8 GB/s + single-stream
serialization) is slower than even runX's mmap path once the OS page cache warmed (53.5 GB of
file reads at 5,656 t/s pp65536!). Options if deep-prompt prefill matters: hybrid ranked
complement (4-6 GiB hottest streamed experts), or shrink tier-2's streamed share (place fewer
distinct experts on the 4090 under cold-tail). LAN use (short prompts) unaffected.

## Transport experiment + Codex conclusion agreement (final)

Arms (identical flags/placement/power): runY PeerStage-both 4,194 t/s pp65536; runZ raw-P2P-tier1
3,777; runZA cached-query 3,277 (single-pass noise band ~±500). Direct P2P for tier 1 is a
MEASURED LOSS; reverted (6ad3a0ab), PeerStage stays for all tiers.

Codex final agreement (both passes):
- Revert: YES. Causal explanation (hop vs serialization vs schedule) stays provisional - the arms
  changed transport + buffering + schedule together, exactly the confound the review predicted.
- Tier-2 RAM duplicate: DEFERRED. It is not just low-value (762 experts ≈ 0.7 s/chunk) - it would
  not even be READ without new source-selection code: every prefill consumer (stream.cpp:30/35,
  expert_stream.cpp:28 other_card, cpu_experts.cpp:58, ahead.cpp:38) selects the exclusive tier
  BEFORE any pinned-RAM check, and blob()'s mmap fallback lurks behind a naive duplicate.
- My hop-bandwidth attribution ((b), 7.25 vs 14.5 GB/s) is NOT accepted as established: 4-6 GiB of
  ranked duplicate covers only 13-20% of tier-1's per-pass volume, and decode-heat ranking is not
  necessarily prefill-byte ranking. "Attribution final" and "tier-1 is fine" downgraded accordingly.
- Dominant cause: UNRESOLVED. Required before any further implementation: per-chunk instrumentation
  (source tier bytes, D2H/H2D durations via same-device timing - iss_ms measures host issuing,
  not GPU transfer; exposed destination waits, ring backpressure, chunk boundaries/borrowed slots),
  then alternating arms at pinned placement/fixtures.
- Decision posture: zero-RAM mode stands as built (decode clean, 23 GiB freed, Q4_K_XL enabled);
  prefill cost is real (~-50%) and its remedy is not yet identified. Smallest-measured-remedy rule
  applies: streams-with-joins for exposed blocking, targeted pinned complement only for a measured
  source-bandwidth limit, loan/chunk changes for repeated-pass costs.

## Instrumentation results (runI3) — attribution resolved

Per-request source dump (66,617-token prompt, 3,536 t/s):
- tier 1 (5090): 90.29 GiB over 7,588 ms D2H busy = 4.7 GB/s effective (PeerStage pipeline cap;
  the link does 13.8 d2d)
- tier 2 (4090): 33.07 GiB driver-staged direct (no window; no P2P)
- TOTAL 123.4 GiB = 2.2 passes over the full 56.2 GiB expert set for ONE prompt

Dominant term: streamed bytes (each ~32K chunk re-streams nearly the whole distinct expert set;
2-3 chunks → 2.2x). Second term: effective bandwidth (4.7 GB/s tier-1 vs the old 14.5 GB/s
pinned H2D). Remedies now measurable:
- kill re-streaming (source once per prompt, not per chunk) = the -45% lever
- deepen PeerStage pipelining (more buffers/streams with a join) = 4.7 → 13.8 GB/s on tier 1

## Corrected attribution (Codex data review round 2) + agreed sequence

The first instrumentation misindexed windows (creation order vs device): the printed 4.7 GB/s was
tier-2 window bytes over tier-1 totals. Fixed (27cca8f1): device-keyed windows, setup()-started
windows for lazy stages, PeerStage/raw branch counters, always-printed.

Corrected (runI4): tier-1 90.29 GiB / 11.86 s window = 8.2 GB/s window rate (59% of link; copy-only
unknown - window includes waits/idle). Tier-2 33.07 GiB (35.5 GB) / 11.89 s = 2.99 GB/s, at/above
its measured 2.8 link reference - close to transport capability. Windows are NOT busy time and NOT
critical-path proof (they overlap each other and compute).

Codex verdict (agreed):
- R1 dropped from first place (its justification was the misindexed number; headroom unmeasured).
- "Reduce slow-source traffic first, prioritizing tier-2 bytes" - but a bounded tier-2 duplicate
  experiment may beat a large R2 redesign to the punch.
- Full-prompt main-card residency cannot fit (~56 GiB distinct set > 32 GB card); a bounded
  prompt-lifetime retention pool (keyed by (layer,expert), prioritized by saved-transfer-per-byte,
  protected from ring overwrites) is the smallest R2; layer-major scheduling is the full-elimination
  candidate (major scheduler surgery - GDN/QSA/PLE/checkpoint state).
- RAM-duplicate capacity = distinct covered set, not the 33 GiB cumulative; needs the pinned-source
  preference rule (stream.cpp:30 selects tiers before checking pinning).
- Sequence: (1) unique/repeated byte counters per chunk + retention capacity, (2) bounded
  main-card retention vs bounded tier-2 duplicate - implement the smaller first, (3) cold ABBA
  validation, (4) layer-major only if bounded remedies leave enough measured cost.

## Sequence step 1 complete (runI6): the retention decision data

Request-delta instrumentation (66,617-token prompt, 3,534 t/s):
- 17,956 unique experts streamed once = 41.12 GiB (the prompt's true distinct set)
- 82.24 GiB REPEATED across the ~3 chunks = 67% of all tier traffic
  - tier 1 (5090): 60.20 GiB repeats (of 90.29)
  - tier 2 (4090): 22.05 GiB repeats (of 33.07) ~= 7.9 s at its 2.8 GB/s link
- Both tiers 100% PeerStage, 0 raw copies (branch counters; old 'direct' label confirmed wrong)

Decision math for step 2 (bounded duplicate vs bounded main-card retention):
- Main-card retention pool: 41 GiB unique set > ~12-15 GiB available => partial coverage; the
  repeats it absorbs come back at 8.4 GB/s window rate - but it also frees tier-1 D2H windows.
- Tier-2 scoped retention (RAM duplicate of tier-2's streamed set): needs ~11 GiB (tier-2's
  unique share ~ 33.07-22.05) pinned; removes 22.05 GiB of the slowest traffic entirely.
- Both bounded; the smaller-viable-first rule picks by implementation risk, not just bytes:
  the tier-2 duplicate reuses the complement machinery + needs Codex's source-selection rule;
  main-card retention is new machinery (pool, protection from ring reuse, restoration).
