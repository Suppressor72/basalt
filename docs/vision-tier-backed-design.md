# Design: tier-backed vision under zero-RAM exclusive mode

STATUS: IMPLEMENTED and live on the daily driver since 2026-11-22. Build lineage (all
sha256-verified; deterministic builds — a clean rebuild of the final tree reproduces the
final hash):

| build | role |
|---|---|
| 27754059 | the frozen pre-work baseline (snapshots/basalt-known-good-20261117) |
| 6839e5ad | phases 1-2 (preserve, fatal channel, transactional restore) |
| b077133d | + the full-diff review's fix set |
| 1f3745e7 | + the final re-review's fix set (first production flip) |
| 22c5d8f4 | + the convergence fixes — the promoted production build |

The implementation record with measured numbers is docs/vision/implementation.md; the
multi-review history (five adversarial passes, findings and dispositions) is preserved in
the work log alongside the bench artifacts outside the repo.

## Need

Basalt-served Qwen3.8-Flash-Next becomes the daily driver; vision must be part of the STANDARD
config, first-class: no mmap refills, no SSD traffic, no slow path. Current state: the pack HAS
the vision tower (mmproj 27L/1152w, ~869 MiB weights + ~720 MiB work = ~1.55 GiB device arena at
4096 merged tokens); `vision` is off in config; the encoder works by borrowing expert-cache tail
slots at encode time and restoring them after.

## The two defects under zero-RAM (measured/design-verified)

1. RESTORE is host-backed: `vision.cpp:~227` refills lent slots via `srcp->blob()`; with the
   places-only complement every miss falls to `mapped_blob()` -> page cache/SSD. An image would
   pull up to ~10.97 GiB (the 4,793-slot runtime loan size) through the mmap, first time cold.
2. PRESERVE doesn't exist: `image_lend_floor` returns 0 when `in_ram` is empty (zero-RAM), so the
   encoder may overwrite tail slots whose experts have no RAM home and no tier copy - the expert
   survives ONLY because the file still holds it (mmap on next use). Correct but slow; the same
   hole the prompt-loan path had before piece 2.

## Design (mirrors the prompt-loan tier machinery exactly)

A. PRESERVE-BEFORE-LEND in `enc_command` (vision.cpp), before the `p.lent` collection loop:
   - Gather `lend_out` = experts with host_res >= first (the slots the encoder will take).
   - Exclude: already-tier-resident (tier_of(l,e) >= 0), RAM-home (src.has_resident) - same
     filters as prompt.cpp's lend landing.
   - Land the rest on tiers: exclusive_land_from_main(lend_out, host_res, ...) fastest tier
    first (peer_gbps order) - the existing, battle-tested batch op (one sync per batch).
   - Unpreserved leftovers (tier spares exhausted): WARN + accept mmap restore for those
     (bounded by tier spare capacity; the 4090's ~18.7 GiB spare arena covers the 1.55 GiB
     encoder arena with huge margin - in practice zero leftovers).

B. RESTORE-FROM-TIERS after `vis_enc.detach()`: replace the blob() refill loop with:
   - `fill_from_tier(slot, layer, expert, adapt_stream)` first (D2D, 13.8/2.8 GB/s class);
   - host blob() fallback only when no tier holds it;
   - sync BOTH streams before the residency publishes (adapt_stream + the queued stream-0 fills), same shape
     as refill_issue's any_d2d handling.

C. LEND FLOOR under zero-RAM: pass a synthesized `in_ram` view to image_lend_floor where an
   expert counts as "in RAM" if EITHER src.has_resident(l,e) OR tier_of(l,e) >= 0 OR tier spare
   capacity covers it - simplest correct v1: treat all-covered (our full-coverage boot) as
   floor = first-slot-of-unpreservable; since spares >> arena, floor stays 0 and A handles it.
   The refusal message when spares genuinely run out remains the backstop.

D. CONFIG: `vision: dynamic` in basalt_config.json models[0] (standard config change, part of
   the daily-driver baseline). NOT cpu mode (daily driver wants the fast path; cpu encoder is
   the fallback for interference-sensitive windows).

## What this is NOT

- No permanent VRAM carve-out (the borrow-and-restore design keeps zero idle cost; the encode
  itself runs at GPU speed on borrowed slots - that part is already good).
- No change to the encoder itself (weights, kernels, geometry untouched).
- No rollback of zero-RAM; no complement growth.

## Performance expectation

Encode: unchanged (GPU arena, NVDEC ingest, ~1.55 GiB working set).
Preserve + restore: 1.55 GiB x2 over D2D (13.8 GB/s tier-1) ~ 0.25s added per image batch,
vs the mmap path's first-image multi-GB page-cache misses (seconds, cold). Steady state with
page cache warm: still slower than D2D + it dirties 10+ GiB of page cache (RAM we freed).

## Validation gates

- V1: boot with vision: dynamic + tier machinery; send an image via the chat API; assert:
  correct content answer, 'expert tiers: ... files 0 blobs' unchanged, no 'image encoder:
  refused', encode time logged (< 1s class), preserve/restore landings visible in engine log.
- V2: image + deep prompt interleaved (KV pressure + encode at once): no refusal, answers
  correct, engine stable.
- V3: regression bench (conv/struct/prose + pp) unchanged within noise (the machinery only
  runs on image requests).
- V4: 10-image burst (page-cache pressure): file reads stay ~0 (D2D restore working), RAM
  flat.

## Codex review points (to be reviewed before implementation)

- Ordering: preserve pass must run BEFORE the p.lent loop clears host_res (else the tier landing
  has no live slots to copy from) - and AFTER kv_give_back stabilizes `first`.
- attach() failure path: if the encoder cannot be placed AFTER we preserved (landed experts on
  tiers), the restore loop must still run from tiers (not skip); today's early return on
  fill failure must not strand lent experts.
- `res_publish()` timing: publish tier residency before attach (decode may run between?).
- Concurrency: enc_command runs between requests (script command); no decode in flight - but
  verify the same assumption the prompt path makes.

## D6: tier-copy ownership and reclamation (decided 2026-11-22, phase 3.1)

Ownership: after a PROVEN main-card restore (or refill), the main-card copy is the
authoritative one; a tier copy of a main-resident expert is a duplicate - a cache of the
displacement history, not a source of truth. Decode reads main residency before tiers
(cleared in the zero-RAM piece-2 review), so a duplicate can be forgotten without any
copy: the expert still serves from main.

Retention is the default, because it is what makes repeated displacements cheap: the 2.5
recovery image preserved 24 of 458 experts in 29 ms (vs 718 ms cold) precisely because
434 of the displaced set was already duplicated from earlier same-geometry requests.
Eager release after each restore would re-pay the full landing on every repeat -
rejected on that measurement.

Reclamation is LAZY, at the moment a preservation landing needs spares and the tier's
free list is empty: scan the tier's residency for duplicates (tier holds it AND the main
card holds it), forget them (res_ = -1, slot rejoins free_), and retry the landing.
Refusal (D5) happens only when free spares PLUS reclaimable duplicates cannot cover the
need. The leftovers of the walk take RAM homes (below): refusal happens only when the RAM
above the floor cannot hold those either. The scan is a table walk - microseconds against a multi-hundred-ms landing batch.

Safety (learned the hard way - two caught bugs): reclamation runs ONLY inside the
encoder's enc_command, whose entry drains everything (apply_pending, xq_drain,
cudaDeviceSynchronize) and refuses when a prompt loan is out - the one place where no
fill_from_tier or PeerStage read can be in flight on a slot being freed (landings write
FREE slots, reads read HELD slots; reclaim must never turn a held slot free while a read
holds it, and the KV/prompt landing sites run beside streaming slots, so they never
reclaim). The API boundary requires the caller's FULL destruction set as the protect
list. Slot capacity is per layer: the landing checks a free slot's capacity against the
incoming expert's blob before copying (a reclaimed small slot must not take a large
expert - it would overrun its neighbor). Capacity policy: an image whose displaced experts cannot
all be kept somewhere REFUSES (never the mmap fallback the original design text below prescribed -
superseded by plan D5 after the 0.2 measurements). Under exclusive full coverage spares +
reclaimable duplicates cover any preservation need while the main cache exists, so tier
capacity alone never refuses (the ~6.4K tier-2 spares hold
duplicates in steady state; the landing capacity-check may strand an oversize expert
on a small-slot-only tier, which falls back to the next tier or a RAM home).
What the walk leaves over goes to RAM homes: each is copied from
its slot into a home for the length of the loan (the `--vram-elastic` homes) and read back
into its slot with the refill. The leftovers are few under full coverage (an oversize expert
on a small-slot-only tier) and every expert the arena takes past the RAM-backed slots where a
tier opens no spare slots (one tier card: the adaptive swaps leave main-only experts there).
A take that fails (the RAM above the floor cannot hold them) refuses; a RAM copy or wait
that fails ends the engine.

Validation (3.2's job): the churn soak asserts THIS invariant - per-tier free-slot and
duplicate-count trajectories stay bounded, the deliberate near-exhaustion test drives
spares toward zero and must show reclamation (not refusal) with text service unbroken.

## Implementation notes (2026-11-17, phase 1)

- Preservation refusal DIFFERS from the prompt loan by design (plan D5): a prompt loan whose
  tier preservation runs out WARNS and proceeds (the mmap refills the lent slots; a request's
  cost, not the engine's — prompt.cpp). An image REFUSES before borrowing: images are rare,
  and the ~1-11 GiB synchronous mmap restore an accepted image would run (measured 0.2:
  1,860 ms refill / 1.13 GiB file reads for ONE 1024px image at 59% cache warmth) stalls text
  service behind it. Not a mirror — a deliberate asymmetry.
- RAM homes for what the tier walk leaves over (few under full coverage; every expert past
  the RAM-backed slots where a tier opens no spare slots, as with one tier card - the
  adaptive swaps leave main-only experts there): `QfnRuntime::experts_to_homes` copies each
  from its live slot into a home before the loan (`FileExpertSource::homes_take` /
  `homes_commit`, the elastic VRAM's machinery), the refill reads it back, and
  `homes_release` gives the places up and returns the loan's regions in the same call - RAM
  held only while the image is encoded, never the file. A take that fails refuses like a
  failed landing; any error in a RAM copy or its wait ends the engine, like an unproven
  refill.
- Enqueue-failure handling (plan 1.2a): the failing tier's landing stream is DRAINED
  (PeerExperts::read_wait — the same stream exclusive_land_from_main enqueues on) before the
  refusal; landings earlier tiers already committed stay published (harmless duplicates).
  A drain failure IS fatal since 2.1: `ERR fatal: <message>` on stdout (the server's pump
  terminates the process on that prefix and restarts a fresh engine; the engine also exits
  itself, code 2, without another command or the graceful flush).
- Scope: the preservation pass and its refusals run only under exclusive tiers
  (peer.valid() && peer.exclusive()). Non-exclusive boots keep the RAM-complement restore.

## Codex review verdict: APPROVE WITH REVISIONS (2026-11-17) — all accepted

R1 (floor diagnosis corrected): under places-only the in_ram vector is NONEMPTY-zeroes (complement
is still ready), so the floor does rise above unbacked slots; the actual opening is
min(floor, p.first) deliberately keeping the prompt-loan region lendable. Preserve-before-lend
(A) is the correct and sufficient fix; no floor change needed for correctness.
R2 (placement confirmed): preservation goes after KV give-back + final `first`, immediately
BEFORE the p.lent collection loop (vision.cpp:~184) - host_res still maps live slots there.
Preservation failure aborts BEFORE clearing residency or attach (slots intact).
R3 (fill_from_tier ambiguity): its false means 'no tier' OR 'copy failed' - must distinguish, or
a broken tier path silently reintroduces mmap. Add an out-status or a has() pre-check + separate
copy-error signal.
R4 (transactional restore - the big one): today's refill-failure paths leave partial state
(p.lent populated, residency unpublished, void return, serving continues). Required: drain issued
work, sync BOTH streams, assign + publish residency, clear the loan; if restore cannot complete,
fatal/recoverable state - never continue serving with a half-restored cache. Attach-fail already
flows into restoration - preserve that structure; attach can corrupt the arena (encoder_cuda.cu:262),
so old-bytes assumption is void.
R5 (active-batch cap): batch_on() clamps room to kLendCapDecoding=1216 slots; if the 1.55 GiB
arena needs more, vision REFUSES and give-back cannot help. Must measure our slot geometry; if
the arena > 1216 slots, the cap needs a vision exception or the refusal is the designed backstop.
R6 (spare lifetime): preservation consumes free_ entries; restoration copies back WITHOUT
releasing tier copies (peer_experts.cpp:967 keeps them). Decide: retain (bounded duplication,
spares drain over many images + KV churn) vs release-on-restore (fresh D2H per image). Start:
retain; monitor spare depth in validation.
R7 (video): ENCV preprocess runs batch windows DURING decode (vision.cpp:97) - same preserve/
restore treatment applies; validate video explicitly.
R8 (measurement): ENC OK timing excludes preserve/restore; use full phase log + API latency +
text-decode-after-vision (retained tier copies change placement). Failure-injection recovery
tests required before the STANDARD config flips.

Implementation order: R2 preserve pass -> R3/R4 restore (status-distinguished, transactional) ->
R5 measurement/cap decision -> config vision:dynamic -> V1-V4 + failure-injection -> then, and
only then, declare the standard config.
