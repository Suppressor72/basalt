# Tier-backed vision: implementation record

Status: live in production (2026-11-22). Design: [vision-tier-backed-design.md](../vision-tier-backed-design.md).
What follows is the implemented end state and its measured behavior; the full work log
(phases, injections, five adversarial review rounds with dispositions) is preserved
outside the repo alongside the bench artifacts.

## What was built

The in-engine vision encoder (`--vision dynamic`) serves images and video under the
zero-RAM exclusive configuration with NO expert file-fallback traffic on the vision path:

1. **Preserve-before-lend** (`src/models/qwen4exp/serve/vision.cpp`): before the encoder
   borrows tail expert-cache slots, every displaced expert without a tier copy or RAM
   home is kept: it lands D2D on a tier (`PeerExperts::exclusive_land_from_main`, fastest tier
   first) through the preservation walk the elastic KV and the prompt loans share
   (`preserve_on_tiers`, `src/models/qwen4exp/serve/expert_residency.hpp`). What the walk
   leaves over is copied from its slot into a RAM home for the length of the loan
   (`QfnRuntime::experts_to_homes` / `homes_release`, the elastic VRAM's homes) - what a tier
   that opens no spare slots could not take. An enqueue
   failure drains the tier and refuses (fatal when the drain fails); a home the RAM cannot
   hold refuses, and any error in a RAM copy or its wait ends the engine
   (an image never accepts the mmap restore a prompt loan tolerates - measured basis:
   the as-is path spent 1,860 ms of refill and 1.13 GiB of file reads per image).
2. **Fatal channel**: `Runtime::fatal` (atomic) + `Flow::fatal`; vision prints
   `ERR fatal: <message>`, the process `_Exit(2)`s without the graceful flush, the
   wrapper's pump (`serve/engine/process.py`, FATAL_PREFIXES) terminates the engine and
   publishes EOF, and the next request restarts a fresh engine. Any path may declare
   the runtime untrusted; the declaration is checked first after every dispatch.
3. **Transactional restore**: tier D2D on `adapt_stream` or host fill on the queued
   stream; BOTH streams sync before any residency assignment; the encoder's `detach()`
   must prove its stream finished before refills start; both residency publishes are
   checked, and a failed one ends the engine (`res_publish`, publish-after-proof
   everywhere). Tier copy failures are never silent
   (`fill_from_tier_ex`: tier-held-but-failed is an error, not a host fallback).
4. **D6 lazy duplicate reclamation** (`PeerExperts::reclaim_duplicates`): when the
   vision preserve loop finds a tier's free list empty, it forgets tier copies of
   main-resident experts (protected by the full destruction region, size-filtered) and
   lands again. Reclamation runs ONLY at the encoder's device-synced quiet - the
   landing invariant (writes to free slots, reads from held slots) forbids it anywhere
   streams may be in flight.
5. **Publish-after-proof in the KV machinery**: `cache_regrow` assigns residency only
   after both streams prove; the shrink site reconciles on partial failure and checks
   its upload; `apply_pending`/`issue_pending` publish nothing on failed peer events
   (graceful: entries stay not-resident); xq staging failures are masked out of
   publication and set fatal; slot capacity is checked at every tier-placement door
   (slots are sized per layer - an oversized copy would overrun its neighbor).
6. **Wrapper hardening**: encode timeouts retire the wedged generation; the fatal
   reason reaches the triggering request's error; the batch generator binds its queue
   and guards its sends by process identity (full generation binding remains documented
   upstream debt: [../batch-reader-generation-binding.md](../batch-reader-generation-binding.md)).

## Measured behavior (3-GPU exclusive zero-RAM; power limit 550 W on the decode cards; the last row: one tier card)

| metric | as-is (0.2) | tier-backed |
|---|---|---|
| image restore (refill) | 1,860 ms, 458 file blobs (1.13 GiB) | ~450-510 ms, **0 file blobs** |
| preserve cost (cold / repeat geometry) | - | 718-739 ms / 29 ms |
| cold image TTFB (fresh process, first request) | 5.06 s end-to-end | **1.41 s** |
| steady image TTFB | - | 0.69-0.75 s |
| text-stream pause under concurrent encode | - | 2.28 s (bound 3.0) |
| vision embeddings vs baseline | - | bit-identical (2.62 M floats, diff 0) |
| text benchmarks (ABBA vs frozen baseline) | - | no regression (candidate >= control; decode window 7.3-7.9 ms conv, 12.3-12.7 ms struct at 550 W) |
| churn soak | spares drain terminally | 33/33 OK, 54 reclaims, greedy identity held |
| after the walk was shared with the K/V and prompt loans, and every residency publish checked | - | greedy identity vs the build before; embeddings identical; 16/16 churn rounds; 3 fault injections clean |
| one tier card (its tier opens no spare slots), 17 images after long prompts, the server under a 38 GiB cap with a 4 GiB RAM reserve | churn images refused | 17/17 served by the RAM homes of the leftovers: 15 loans, 2,450 MiB taken and given back (every pair equal in the log, and the server's shared memory fell by the loan's size after each large one); the largest 127 experts / 299 MiB copied in 207 ms and back in 57 ms; about 0.25 s more in the encoder's lend and refill phases for such an image; four such images' embeddings byte-identical to the three-card build's; greedy text identity vs the build before held on one and two tier cards |

Validation history: admission matrix (D4: max-geometry k=685 << batch clamp 1216);
two injection batteries (every copy/sync/attach/encode seam, fatal/restart integration
end-to-end); churn soak; both video ENCV branches (CPU-decode path validated; H.264/
NVDEC hardware decode unexercised - no encoder on the box); cold-start, parity,
multi-session, interleaved, ABBA, proxy-route (key-gated proxy -> basalt-flash-next,
log-verified). Two silent-corruption bugs were caught by the soak and the validation
battery before shipping (mid-landing self-cannibalization; reclaim vs in-flight tier
reads) and fixed; five adversarial review rounds converged 12 -> 4 -> 1 -> 0
corruption-class findings.

## Operational notes

- The gitignored `basalt_config.json` carries the deployment changes (vision on for the
  standard model; the KV admission budget). Serving settings live there, not in docs.
- Client-facing: the model advertises `input_modalities: [text, image, video]` via
  /v1/models automatically; image parts accept data URLs or local paths, video parts
  the same (y4m verified; containers the engine's FFmpeg reads).
- Residuals (documented, none blocking): batch-reader generation binding (upstream);
  memory.cpp VRAM rollback transactionality (NVDEC loan gated off under exclusive);
  mixed-size reclaim refinement; H.264/NVDEC decode validation; non-exclusive-boot
  empirical testing of the publish-suppression paths.
