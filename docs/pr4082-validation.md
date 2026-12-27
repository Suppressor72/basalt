# PR #4082 validation (rebased onto main 9e5ad6817, 2026-12-26)

Worktree: /home/greg/llm/.worktrees/pr4082-validate (detached, rebased
commit amended with conflict resolutions; NOT pushed).
Binary: Release, BASALT_MODELS=mistral5, CUDA arch 120.
Workloads: same Phase 0 prompts (~58k tokens actual), decode exactly
5000 (A/conc), temp 0. Drivers: /tmp/flex-bench/driver6.py, driver7.py,
driver8.py (ephemeral /tmp).

## Results (tp-batched, --max-running 16, ctx 524288)

- Startup: 14.4 s (tp16), 13.4 s (tp1 config, same binary)
- A single (58k/5k): 10.742 s, ttft 2.451 s — preserved vs old tensor
  baseline 11.1 s (prefill 2.3 s, decode 579 tok/s)
- Concurrency 2 makespan: 16.997 s (both requests 5000 tok)
- Concurrency 10 makespan: 62.797 s, 10/10 completed
  aggregate 50000/62.8 = 796 tok/s — vs tensor-1slot 125.7 s (399),
  poolx2 106 s (479), poolx3 95.2 s (525). Batched tensor beats
  poolx3 makespan by 34%.
- Per-request walls conc10: 49.5–62.8 s; TTFTs 1.4–43.2 s (prompt-read
  serialization queues prefills, as designed)
- Smoke run only: one conc10 repetition, prompt-cache reuse on
  several requests, auto expert placement, no power limit recorded,
  baselines from a different binary/session. Not ABBA evidence
  (Codex review 2026-12-27).

## Identity (greedy text, 3506-token prompt, 500 decode)

- tp1 vs tp16-alone: first diff at char 333.
- tp1 vs tp1 (back-to-back, same server): first diff at char 287.
  => bitwise greedy identity is not a property of this engine even at
  slots=1 (atomic-reduction argmax wobble); cross-slot divergence is
  inside that envelope. Text-hash identity is not a valid gate here;
  use tp2_parity-style checks.
- tp16 under load (concurrent 58k dummy): probes completed normally
  (2598 / 2494 chars, 500 tok). One earlier empty response under load
  (driver7) did not reproduce.

## Rebase resolutions onto 9e5ad6817 (143 commits)

Conflicts (4 files): tp_ops.cu (kept upstream P2P inbox guard + 4082
16-row chunk loop), model_tp2.cpp (alloc sizing combined with upstream
words=true; duplicated upstream helpers/recovery functions removed —
helpers verified byte-identical to model_tp2_weights.cpp copies,
recovery functions equivalent to model.cpp copies with namespace
qualification differences), session_tp2.cpp (dropped both conflict
sides: upstream moved kv_trim_tp2/settle_tp2 to
session_tp2_draft.cpp/session_tp2_settle.cpp; settle retains CUDA
graph capture+replay upstream — earlier "graph capture dropped"
note was WRONG, corrected after Codex review 2026-12-27),
memory_plan_test.cpp (kept both declarations). Plus fixes: missing
brace after tp_recover_or_exit (shared-brace artifact),
moe_local_tp2 caller passes w.ids.

## Not done

- Parity tests RUN after Codex review (2026-12-27, build-tests):
  mistral5_memory_plan_test exit 0; mistral5_tp_ops_test 1356 passed
  0 failed (CUDA_VISIBLE_DEVICES=5090 pair); mistral5_tp2_parity
  --quick ALL PASSED (single-session fixture — validates rebased
  tensor numerics, not multi-slot batch parity). ABBA vs upstream
  binary done 2026-12-27 (below); earlier HTTP numbers remain
  smoke-grade. Multi-slot parity fixture added after Codex review
  (Pass 4 in tp2_parity, batched slot0 vs solo: cosine 1.0000000,
  KL 0, top8 8/8, greedy 16/16 — PASS, --quick ALL PASSED).
- BLOCKER? (Codex review): planner provisions 64 batch rows at
  slots=16/drafts=3, but mx8_tp2 throws >32 rows for paired
  down-projections (session_tp2.cpp:90; this pack's ffn_down is
  paired). NOT reproduced in serving probes: conc10 (62.8s, all ok)
  and conc16 short-prompt probe (16/16 complete, 23.4s makespan, no
  throw) — batch grouping apparently keeps body_tp2 rows <=32.
  Remaining question for the author: confirm the grouping cap holds
  for all slot/draft mixes, or slice paired projections to <=32 rows.
- Other Codex majors (original PR design): failed TP batch can poison
  pair / late slot refusal invalidates earlier slots; deferred settle
  can credit newer window's expert choices; MTP draft metadata
  early-return hole; dry-run memory estimate misses enlarged link
  allocations. Mixed-slot decode body runs uncaptured (cost to
  measure); settle itself retains upstream graph capture.

## ABBA vs current-main baseline (2026-12-27, same session)

Candidate = rebased 4082 (`885ab108c` incl. Pass 4 fixture), baseline =
clean main `9e5ad6817` binary built separately. Order C-B-B-C per
workload; expert tiers pinned (--diag-tier-frozen --diag-tier-ram 256
--diag-tier-vram 250, reproducible on), identical placement in every
run (3756+3756 GPU slots, 7336 doorbell, RAM tier 46.2 GiB), 450W
power limit on both 5090s recorded per run. Same Phase 0 workloads
(~58k prompts, exactly 5,000 decode).

- A single wall: candidate 22.671/22.525 (mean 22.598) vs baseline
  22.235/22.526 (mean 22.380) — within 1%.
- B conc10 makespan: candidate (tp16) 223.984/226.963 vs baseline
  (tp1) 270.209/272.514 — 16.9% lower makespan, +20.3% aggregate
  throughput (221.7 vs 184.3 tok/s). All 40 responses completed.
- Pinned absolutes are slower than auto-placement Phase 0 (A 22.5 vs
  11.1 s; candidate B 225 vs 62.8 s) because the pinned VRAM tier is
  smaller (doorbell-bound); ABBA isolates the binary/config effect.
- Conc16 short-prompt probe (candidate tp16, auto placement): 16/16
  complete, 23.4 s makespan, no mx8_tp2 throw (see BLOCKER? above).
