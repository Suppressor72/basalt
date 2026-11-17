# Design: tier-backed vision under zero-RAM exclusive mode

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
   - sync BOTH streams before res_upload (adapt_stream + the queued stream-0 fills), same shape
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
- res_upload() timing: publish tier residency before attach (decode may run between?).
- Concurrency: enc_command runs between requests (script command); no decode in flight - but
  verify the same assumption the prompt path makes.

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
