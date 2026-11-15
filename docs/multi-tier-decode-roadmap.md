# Basalt Multi-Tier Decode Roadmap — Making a Slow Peer Increase Throughput

**Date:** 2026-11-15/16
**Status:** working doc, local only (not for upstream until validated)
**Context:** PR #343 validation (comment posted) measured a third expert-tier peer
(RTX 4090, chipset Gen3 x4) *reducing* decode 17% and prefill 26-29% on a pack that
fits two cards, and 2.2x worse wall time in a 5-slot 256K shared-KV config with
8 GiB of experts pushed to SSD. This doc records the source-level root causes
(Codex consultation, 2026-11-16) and the fix roadmap.

## Measured baseline (all on this box, IQ4_XS pack, community preset)

| Config | decode_tps | prefill 16k | prefill 64k | SSD spill |
|---|---|---|---|---|
| 2x 5090 | 580.5 | 4665.9 | 8747.3 | 0 |
| 2x 5090 + 4090 peer | 481.6 | 3435.2 | 6245.4 | 0 (bench) / 8 GiB (5-slot serve) |

5-slot serve test (5 concurrent ~67K fills): 180s wall (2-GPU) vs 394s (3-GPU).
Pinned-tier greedy parity: only 2% slower 3-GPU (142.3 vs 139.3 tok/s) — the -17%
appears under the adaptive/bench workload, implicating placement, not kernels.
Kernel correctness on the Ada peer: proven (128/128 identical greedy token ids,
4090 demonstrably computing 10.78 GiB of experts; see PR #343 comment).

## Root causes (source-verified)

1. **Reservation ordering** (dominant for the 5-slot regression): tier staging
   reservations are taken BEFORE the RAM complement is sized. The third tier's
   machinery consumes ~6.5 GiB of the lend region first; the complement is sized
   from what remains. A capacity-adding GPU makes RAM tighter. Under 5-slot KV
   pressure this inverts into file-backed experts ("not enough RAM") and the
   2.19x wall regression.
2. **Bandwidth-proportional placement equalizes resident_count / peak_bandwidth
   across tiers**, treating a 1.8 TB/s P2P'd 5090-tier and a 1 TB/s
   chipset-attached 4090 as interchangeable service rates. Hot experts move to
   the slow card; every decode window's critical path now includes the slowest
   tier's transport (2.8 GB/s h2d measured).
3. **Prompt splitting is disabled on 3+ unlike cards**, removing the fast pair's
   prefill pipeline benefit when a slow tier joins (part of the 26-29% prefill loss).
4. Sparse participation (skip idle peers) is already partially implemented
   (doorbell n_peer==0 fast path, dec_moe.cuh:225, dec_moe_peer.cuh:174);
   residual costs are ring headers, doorbells, idle grid barriers, unconditional
   window launch/drain. Smaller factor.

Honest caveats on the -17%: community rows are sampled (draft acceptance differs
per config); not a controlled kernel measurement. File-access counters do not
prove physical SSD traffic (page cache may satisfy them). The 2%-pinned vs
17%-adaptive split is the strongest attribution evidence.

## Fix roadmap (priority order)

### Fix 1 — Reservation ordering (RAM complement whole first)
**STATUS 2026-11-16: mechanism partially REFUTED by control experiment.** On a quiet box in generate
mode, the complement is IDENTICAL (34.38 GiB) for 2-GPU and 3-GPU boots — the third tier costs ~0 host
RAM at sizing time in isolation. The bench deltas (42.58 runA vs 36.07 runB, serve-mode engines launched
by basalt-bench in sequence) and the 5-slot serve deltas include environment effects: page-cache warmth
from the previously-run engine (runA read 30 GiB of tier experts through the file; runB read a different
10.3 GiB subset for the 4090, partially cold), the bench harness's own Python/server memory, and mmap
view accounting. The runC budget refusal ("39.44 GiB available") and runD quiet-box rerun (36.13, same
file accesses) show a serve-mode component that DOES shrink — the 5-slot serve path is the remaining
suspect for a genuine per-tier cost (PeerShare host buffers + conversation/checkpoint holds scale with
tiers and slots). Next step: controlled 2-vs-3 GPU SERVE-mode boots on a quiet box (fresh drop_caches
between) to isolate the true serve-mode delta before patching budgeting.
What remains valid: the LEND-region cap logic (budget_lend_room requires budget >= complement + spares
before any lend room is granted, expert_source.cpp:874) and the #342/#366-referenced spare-place
interaction are real code paths; the 5-slot spill needs the controlled experiment to attribute.

### Fix 2 — Cascading hotness placement (cold-tail-only slow tier)
Placement order: main 5090 keeps hottest; second 5090 next-hottest (including
main's KV-displacement victims); 4090 takes ONLY the cold tail below the fast
tiers' capacity; RAM backs loans. Adaptation initially OFF for the slow tier.
Expected: removes the -17% placement cost; the 4090 becomes pure capacity
insurance that cannot slow the hot path.
Risk: medium. Upstreamable as a general "slow-peer placement policy" if expressed
via measured service cost, not card names.
Code blockers found: peer_take() early-returns when xpeers non-empty
(kv.cpp:179); exclusive handling not generalized across tiers
(resident_plan.cpp:220).
Verification: re-run community A/B; expect >= 2-GPU decode (580.5) with 3 GPUs.

### Fix 3 — Asymmetric service-cost weighting (the principled fix)
Replace bandwidth-equalization with per-layer critical-path minimization over:
local execution by format/window width, activation/result transport + fixed
latency, routed probability and distinct-expert reuse, migration cost. Note:
H2D bandwidth is NOT the right local weight (resident decode doesn't move
weights); use measured service cost. Model-agnostic, costs supplied as inputs.
Expected: "add any card" usually helps or is neutral.
Risk: high (needs a cost model + measurement harness). Upstreamable.

### Fix 4 — Keep fast-pair prompt split with a slow tier
Adding a capacity peer should not remove the fast pair's prompt-split eligibility.
Expected: recovers part of the 26-29% prefill loss. Risk: medium.

### Fix 5 — Sparse-participation tuning (small)
Active-ring queue so idle peers skip intervening layers; measure ring/barrier
residual costs first. Risk: protocol changes. Only after 1-2 land.

## Sequencing decision (2026-11-16)

Fix 1 and Fix 2 are INDEPENDENT mechanisms (1 = RAM budgeting; 2 = placement
policy) but MUST be validated together for the headline claim:

- Fix 1 alone fixes the 5-slot/serve-path regression but not the bench -17%.
- Fix 2 alone fixes the bench placement cost but the 5-slot config still spills
  (its regression is RAM-side).
- The upstream story ("a slow peer no longer hurts") needs BOTH: implement in one
  branch, but validate in two stages — stage A: bench A/B (isolates Fix 2);
  stage B: 5-slot serve test (isolates Fix 1+2 interaction).

Protocol: alternating ABBA runs, identical requests, 550/550/450 W documented;
report ms/window, accepted tokens/pass, per-tier routed entries, migration
bytes/time, file-backed accesses.

## Upstream considerations

- CONTRIBUTING.md currently excludes older architectures; Ada support itself is
  a pending scope decision (PR #343). General peer-management fixes (1, 2, 3)
  are separable from that policy question.
- The rulebook's "one fast path" resists opt-in tuning flags; express Fix 2 as
  a derived policy from measured costs, not a user knob, when proposing upstream.
- Our measured A/B + the mechanism findings in the #343 comment are the evidence
  base for any of these PRs.

## Machine reference

- 2x RTX 5090 (550 W, PCIe 4.0 x8 each, P2P between them via aikitoria patched
  open drivers; nvidia-smi 1,2 under current topology)
- RTX 4090 (450 W, chipset Gen3 x4 slot, display card, no P2P to 5090s; sm_89)
- 5950X (no AVX-512), 61 GiB DDR4 @ ~48 GB/s
- Packs: Qwen3.8-FN-UD-IQ4_XS (keeper), NVFP4-DQ8 (re-downloadable)
- Logs: /home/greg/llm/logs/basalt-bench/{runA,runB,runC,runD},
  basalt-5slot.log, basalt-5slot-3gpu.log
- Build: peer-ada branch bb1867a4, -DPEER_ADA=ON, CUDA 13.1, gcc 15.2
