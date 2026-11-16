# Design: bounded tier-2 RAM duplicate (slow-tier retention)

## Goal

Cut deep-prompt prefill cost by removing the 4090 tier's streamed traffic from its 2.8 GB/s link.
Measured basis (runI6, 66,617-token prompt, request-delta instrumentation):
- 22.05 GiB of tier-2 traffic is REPEATS across ~3 chunks; tier-2's unique streamed set is
  ~11 GiB (33.07 total - 22.05 repeats). At the link's 2.99 GB/s observed window rate the repeats
  cost ~7.9 s of an 18.8 s prompt.
- Tier-1 (5090) is left as-is this round: 8.4 GB/s window rate on a 13.8 GB/s link, repeats
  there (60.2 GiB) are cheaper per byte and a main-card retention pool is separate machinery.

## Design

A pinned host arena holding tier-2's expert set, used as the PREFERRED prefill source for those
experts. Scope: prefill only (decode dispatches to the tier directly and is unchanged).

1. SIZING: at boot, the complement planner (pin_cache_complement) additionally covers tier-2's
   resident picks (the slowest tier by peer_gbps) when exclusive + full coverage holds. Budget:
   the tier-2 set (~11 GiB at boot; grows with landings - see 4). Cap: --slow-tier-dup-gib N
   (default: the boot set size, hard-capped at 16 GiB). This reuses the existing arena/offsets
   machinery: tier-2 picks become complement entries with the lend region still off.

2. SOURCE SELECTION (the Codex-required rule): one shared predicate used by ALL prefill
   consumers. For an expert held by tier 2 (the designated slow tier):
     a. complement entry ready (offset != kNoComplement) -> pinned blob, straight H2D (~14.5 GB/s)
     b. no entry -> the tier's PeerStage path, as today
     c. never the mmap fallback for a duplicate-scoped expert unless the tier copy is ALSO gone
        (explicit availability check, not blob()'s implicit fallback)
   Order matters: the pinned check must come BEFORE the ring_extra tier walk in stream.cpp's seq
   build (~:31-40) and before other_card()'s tier lookup in expert_stream.cpp (~:28), for tier-2
   devices only. Tier-1 keeps today's ordering (its PeerStage path is already fast).
   cpu_experts.cpp's walk and ahead.cpp's lookahead: the duplicate makes those experts PINNED, so
   they become eligible for CPU compute/lookahead where they were excluded as exclusive-tier
   residents. Codex flagged this as a parity confound: gate them OUT (treat duplicate-backed
   experts as if still tier-resident) for the first implementation; revisit later.

3. LIFETIME / LANDING COHERENCE: exclusive_land_from_main() (KV + prompt-loan preservation)
   lands displaced experts into tier-2 spares. When a landing publishes a NEW tier-2 resident,
   the duplicate must gain its bytes or the duplicate's coverage silently degrades. Design:
   the landing's source copy already transits pinned host memory in the PeerStage hop; route the
   duplicate fill from the same host buffer the D2H wrote into (zero extra device reads), keyed
   by (layer, expert), state absent -> filling -> ready, published only after the host copy
   completes. Cap pressure: if the duplicate arena is full, new entries are skipped (coverage
   stops growing; no eviction - weights are immutable and the set is small).

4. CAP EXHAUSTION: boot set + landed growth capped at --slow-tier-dup-gib. Beyond cap: tier-2
   landings still happen (decode needs them) but the duplicate stops growing; prefill sources
   those from the tier as today. Log one line at the cap.

5. WHAT IT IS NOT: not a return of the lend region (the complement still backs no prompt loans);
   not RAM homes for tier-1 or the main cache; decode untouched; sleep/wake untouched (exclusive
   sleep already refuses).

## Expected effect (arithmetic, to be measured)

Tier-2's 33.07 GiB prompt traffic: 22.05 GiB repeats + ~11 GiB first-touch. With the duplicate:
- repeats served at ~14.5 GB/s pinned H2D: 22.05 GiB moves off the 2.99 GB/s link.
- first-touch still streams from the tier once (the duplicate fills at boot from the pack file,
  not at prompt time - boot-time read, one-time).
Savings estimate: ~7.9 s of 18.8 s -> pp65536 from ~3,530 toward ~5,000+ t/s (not all of it is
on the critical path; windows overlap compute).

## Validation gates

- G1: boot line shows the duplicate (size, entry count); prefill source lines show tier-2 traffic
  near zero for repeated experts; 'prefill re-stream: tier dev 2' near zero.
- G2: cold ABBA arms (duplicate on/off), pinned placement, same fixtures: pp65536 + struct/conv
  decode unchanged; greedy identity on a fixed prompt.
- G3: eviction probe (deep prompts forcing KV landings into tier-2 spares mid-prompt): the
  duplicate follows the landings (G1 lines during the probe), answers correct, engine stable.
- G4: cap test: --slow-tier-dup-gib 1 forces the cap; graceful degradation to today's behavior.

## Known risks

- R-A: RAM cost ~11-13 GiB back (of 23 freed). Acceptable per the goal (still ~10 GiB net freed);
  tunable by the cap flag.
- R-B: The pinned H2D competes with tier-1's PeerStage H2D on m.copy - both are 14.5 GB/s-class
  H2D into the same card; total H2D demand could saturate. The ABBA run measures the net.
- R-C: Parity: H2D-sourced weights vs PeerStage-sourced weights are byte-identical (both copy the
  same tier-2 VRAM bytes originally), so greedy identity should hold; verify anyway (G2).
- R-D: duplicate staleness: weights are immutable; entries keyed by (layer, expert) never go
  stale. Slot-keyed caching would - explicitly avoided.

## Codex design review verdict: REJECT AS WRITTEN — revisions required (2026-11-16)

Three blockers, three mediums; all accepted:

B1. LANDING COHERENCE claim was wrong: exclusive_land_from_main is pure D2D (cudaMemcpyPeerAsync
    main->spare, peer_experts.cpp:953) - NO PeerStage, no host buffer to reuse. Revision: keep the
    D2D landing; separately enqueue a main-card D2H into a reserved duplicate entry BEFORE the
    source slot is destroyed (callers shrink at kv.cpp:517 / lend at prompt.cpp:266); publish
    duplicate readiness only after completion; keep the mrb==0 stale-slot guard. The D2H is real
    added work, not free - measure it.
B2. PLANNER: tier-2 picks sit in the gpu_only omission union; appending them to
    additional_gpu_pairs hits the duplicate-pair rejection (expert_source.cpp:116-118). Revision:
    do NOT touch the omission union (it also feeds the lend-off predicate at resident_plan.cpp:408
    - perturbing it could re-enable the broad duplication we removed). Select duplicate pairs via a
    SEPARATE explicit mechanism layered on the same arena.
B3. OWNERSHIP: complement entries are transferable (spare_release at expert_source.cpp:1546 frees
    the offset for reuse; called from peer_experts.cpp:1087 when an incoming becomes tier-resident,
    and other promotion paths). A "no eviction" promise is unimplementable on those entries as-is;
    has_resident() also gates adapt/preservation behavior (peer_experts.cpp:649). Revision: a
    distinct duplicate table (own storage, own lifetime, own lookup) that does NOT flow through
    spare places or has_resident; decode/placement behavior provably unchanged.
M4. CAP: arena is allocated once; no append growth for landed entries; default cap = boot size
    leaves zero headroom. Revision: budget = boot set + explicit growth reserve; define partial
    boot coverage deterministically under a small cap; keep adaptive spare places untouched.
M5. READINESS: offset != kNoComplement is insufficient (pinned() checks actual registration,
    expert_source.cpp:1702; blob() silently mmap-falls-back). Revision: use resident_blob()-style
    explicit lookup; a miss keeps the tier path while the tier owns the expert. Scope covers BOTH
    ring_peer and ring_extra (single-tier --gpu 1,0 boots: the sole peer IS the slow tier - decided
    OFF for v1, require np >= 2).
M6. peer_gbps is VRAM bandwidth, not transport. Revision: select the slow tier by device probe
    (P2P-capable = fast tier; non-P2P = slow tier), pass its process-visible CUDA device id via a
    ring config API; gate on exclusive + full coverage + np >= 2 + cap > 0. Flag parsing in
    arguments.cpp:122 pattern; 0 = off.

Revised status: NOT implemented. The design above (sections 1-5) is superseded by these
revisions; implementation resumes from B2/B3's separate-table architecture.
