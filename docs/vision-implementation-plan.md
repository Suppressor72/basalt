# Vision on the Daily-Driver Config — Implementation Plan & Work Log (v2)

Model: Qwen3.8-Flash-Next UD-IQ4_XS (Basalt, 3-GPU exclusive zero-RAM)
Branch: fix/two-stage-reservation-and-placement
Design doc: docs/vision-tier-backed-design.md (+ Codex review appended there)
This file: the step-by-step plan, checked off and annotated AS WE WORK. Every validation
result, deviation, and finding gets logged here in the section for its step.

v2 (2026-11-17): revised per the adversarial plan review (12 findings, 7 blockers — verdict
"revise before implementation"). All 12 accepted; the v1 text they replaced is summarized in
the Review Log at the bottom. Baseline HEAD for this work: 30697d97 (docs-only ahead of 32c3a7c4).

Status legend: [ ] pending · [~] in progress · [x] done · [!] blocked/needs decision

---

## Phase 0 — Baselines & measurements (before any code)

- [ ] 0.1 Text-only regression baseline, ABBA (2 runs A/B/A or min 3 alternating passes) at
      frozen build 30697d97, pinned placement, stated power limit: conv/struct/prose +
      pp16384/pp65536. Record decode-window ms + passes/s alongside tok/s. Define the noise
      band from the repeats; later phases must fall inside it.
- [ ] 0.2 As-is vision behavior capture — THROWAWAY boot (dedicated engine/wrapper, terminated
      after regardless of outcome): `vision: dynamic`, NO engine changes, one image request.
      Capture: encode/restore timing, file-read delta (logical blobs AND storage reads via
      /proc/io), faults, file-backed RSS AND system cache/available (page cache outlives the
      process — disclose cache history before comparing any later timing to this run).
      Risk note: failed restoration today leaves p.lent populated and residency unpublished —
      the throwaway boot absorbs this.
- [ ] 0.3 Arena-vs-capacity measurement using the ENGINE'S OWN admission math, not an estimate:
      log actual `tokens`, `arena_bytes(tokens)` (encoder_cuda.cu:232), computed `k`
      (cache_slots_for walks real tail offsets, loans.cpp:17), `p.first`, lend floor, batch
      state, room before/after give-back. Matrix: small image, max image (4096 tokens); idle
      boot AND active batching (1216-slot clamp, vision.cpp:160); KV-reduced cache. Assert
      part_bytes(first) >= arena_bytes(tokens) or record the refusal.
      DECISION D4: if arena > clamped room under batch_on() — engineered exception vs
      documented refusal. Must reconcile with V2's "no refusal under stated conditions"
      (define the exact condition set either way).

## Phase 1 — Preserve-before-lend

- [ ] 1.1 Implement in enc_command (vision.cpp, after KV give-back + final `first`, BEFORE the
      p.lent loop ~:184): lend_out = host_res >= first, exclude tier-resident + RAM-home
      experts; land via exclusive_land_from_main fastest-tier-first.
- [ ] 1.2 Failure semantics — TWO distinct modes (v1 conflated them):
      (a) COPY/ENQUEUE FAILURE (corruption-adjacent): drain EVERY affected tier's preservation
      stream (copies may be in flight reading main-card slots — peer_experts.cpp:954 returns
      early on enqueue error while earlier copies still run), then refuse. Fatal if the drain
      itself fails. Consistent handling of already-committed landings from earlier tiers in the
      same batch (they stay — duplicates are harmless).
      (b) CAPACITY EXHAUSTION (policy, not corruption): DELIBERATE choice for images = refuse
      BEFORE destructive borrowing (images are rarer than prompt loans; a synchronous mmap
      refill of ~11 GiB stalls text service; the no-SSD goal governs). This DIFFERS from the
      prompt-loan warn-and-proceed (prompt.cpp:272) — document the difference in the design
      doc; do not say "mirror". Text service continues after refusal (test it).
- [ ] 1.3 Build clean; record hash.
- [ ] 1.4 Validate: boot, image; log landed count, preserve time. Injection: enqueue failure
      AFTER >=1 successful copy AND after an earlier tier committed (not only first-copy
      failure) — assert clean drain + refusal + text service alive.

## Phase 2 — Fatal-propagation architecture (prerequisite to restore work) + transactional restore

- [ ] 2.1 ARCHITECTURAL FIRST (was underspecified in v1): design and implement a real fatal
      channel. Today: reply_err's bool is only a logging flag (vision.cpp:18); the dispatcher
      returns Flow::next unconditionally (commands.cpp:77); Python maps ENC ERR to ValueError
      (process.py:665) and serving continues. Required semantics: on fatal, no further command
      or batch window uses the runtime; outstanding streams terminate with errors; wrapper
      restarts the engine (fresh residency/session state). Implementation candidates: a
      Flow::stop variant for script commands / an engine-exit call at the C++ layer mapped to
      the wrapper's existing restart machinery (the engine already restarts on exit — the
      stall watchdog proves it). Integration test: fatal mid-restore → wrapper restarts →
      fresh boot serves correctly.
- [ ] 2.2 Status-distinguished refill (R3): fill_from_tier_ex returning {sourced: tier|host,
      ok} — "no tier holds it" (legit host fallback) vs "tier copy failed" (error, never
      silent mmap).
- [ ] 2.3 Transactional restore: per lent (i, slot): tier D2D (adapt_stream) or host fill
      (stream 0); then sync BOTH streams; publish host_res ONLY for proven-complete entries
      (enqueue success ≠ completion — a sync failure publishes nothing it didn't prove);
      res_upload(); clear p.lent. Any unproven entry = fatal (2.1 channel).
- [ ] 2.4 Attach/encode failure after arena writes: arena bytes are corrupted
      (encoder_cuda.cu:262) — the existing fall-through-to-restore structure stays; restore is
      MANDATORY in that path (never skip), then reply_err (non-fatal if restore proved
      complete).
- [ ] 2.5 Injection battery (test-only substitution at the copy/sync boundary — NOT an env
      knob (CONTRIBUTING.md conflicts) and NOT CUDA_VISIBLE_DEVICES (changes enumeration at
      boot, can't fail the nth copy)): tier-refill enqueue fail; host-refill enqueue fail;
      adapt_stream SYNC fail (deferred CUDA error — enqueue success then sync error);
      sync_queued fail; attach fail; encode fail after arena writes; each after partial
      progress. Assert: fatal where specified, published-only-what-proved, wrapper restart
      works, no silent mmap. Rebuild clean after removing the injection; rerun the happy path.
      Log every case here.

## Phase 3 — Spare lifetime (v1 gate, not a follow-up) + video

- [ ] 3.1 Ownership + reclamation policy BEFORE implementation (D6): retained tier copies mean
      each distinct encode's experts stay tier-resident; identical repeats are free
      (tier_of >= 0 skips), but KV churn + adaptive placement expose NEW main-card experts over
      a day — spares can drain; the arena-vs-spare margin proves ONE cycle, not
      sustainability. Define: which copy owns the expert after main-card restore; when tier
      copies are reclaimed (note: dropping a duplicate after a proven main-card restore needs
      no D2H — the main copy is verified); the safe bound. DECISION logged with rationale.
- [ ] 3.2 Churn soak (the real spare test): >= 30 requests mixing unique-content images
      (unique BYTES defeats the embedding cache — vision.py:452 — but content variation is
      what changes routing), deep prompts, session create/park, KV growth/give-back. Record
      per-tier free-slot trajectory per request. Assert: no unbounded drain OR the policy from
      3.1 reclaims. Also: deliberate near-exhaustion test — drive spares low, verify refusal
      (1.2b) and continued text service.
- [ ] 3.3 Video ENCV — BOTH branches with logs proving which ran: idle NVDEC path (may shrink/
      regrow the cache via vram_command FIRST — vision.cpp:71 — that restoration must also be
      tier-backed, check its file-read delta independently) and active-batch preprocess
      (vision.cpp:97). One video request per branch minimum.

## Phase 4 — Candidate-config validation battery (standard config UNCHANGED until 4.8)

All image tests below use UNIQUE image bytes per request (embedding cache) and varied content
(routing); "an image request" means one borrow/restore cycle verified in the log, not a
wrapper-level success.

- [ ] 4.1 COLD-START image: fresh process, image as the FIRST request, no text warmup,
      embedding-cache miss. Separate cold vs steady-state latency gates; metric = API latency
      through first streamed token (ENC OK excludes preserve/restore). Define the numeric
      limit before running (proposal: < 2.5s cold end-to-end for a 1024px image, < 1.5s
      steady — adjust from 0.2's measured baseline, document whichever we set).
- [ ] 4.2 Correctness BEYOND plausible answers: deterministic vision-embedding comparison
      against the unchanged encoder (same image, pre/post implementation builds — embeddings
      must match bit-for-bit or within FP tolerance), plus a residency/slot-byte integrity
      check across borrow/restore (the answer an image generates never routes through every
      expert it displaced).
- [ ] 4.3 Multi-session ACTIVE validation: image in one slot WHILE another streams text
      (assert: bounded pause of the text stream during encode — record the pause; eventual
      completion; correct routing); then image + 4 deep sessions near kv-max-mib, both
      admission-success and budget-exceeded (kv.cpp:395 counts cross-session backing); no
      deadlock after cancellation.
- [ ] 4.4 Interleaved deep prompt + image in ONE session (V2 from v1, kept).
- [ ] 4.5 Regression ABBA vs 0.1's frozen baseline (same fixtures/placement/power): within the
      band established there, decode-window timing + passes/s included.
- [ ] 4.6 Modality advertisement is AUTOMATIC (server.py:234, service.py:76) — verify
      observables instead of flipping anything: /v1/models input_modalities, /props, dashboard
      vision-memory line, and one image through the REAL proxy route (vllm.thepurposefulpath
      → basalt-flash-next). Advertisement ≠ encoding success — the proxy image IS the test.
- [ ] 4.7 Codex final review of the full diff; address findings; RERUN affected gates after
      any review-driven fix.
- [ ] 4.8 Only after 4.1-4.7 pass: `vision: dynamic` into basalt_config.json (the standard
      config flip), restart, one confirmation image, declare live HERE.

## Phase 5 — Closeout

- [ ] 5.1 Design doc status → implemented; record final hash table.
- [ ] 5.2 Route comment + client docs (ZCode/Cursor modalities).
- [ ] 5.3 Final summary table: commits, gates passed, measured numbers (cold/steady latency,
      preserve/restore times, spare trajectory).

---

## Reference facts (verified 2026-11-17)

- Pack: vision/mmproj present (27 layers, width 1152, FFN 4304, out 2560); vision/text_vocab present.
- Encoder arena: 869 MiB weights + 720 MiB work (4096 merged tokens / 16384 patches) = 1.552 GiB
  device arena at MAX geometry; actual arena scales with the request's fitted patch count.
- Encoder borrows tail expert-cache slots at encode time; restores after; zero idle VRAM.
- Runtime prompt loan under zero-RAM: 4,793 slots / 10.97 GiB observed (runI6) — the encoder's
  gate (vision.cpp:25) is satisfied by the RUNTIME loan.
- Today's restore: srcp->blob() → mapped_blob → page cache/SSD under places-only complement.
  Today's refill-failure path leaves partial state and SERVING CONTINUES (void return,
  dispatcher Flow::next, Python ValueError) — upstream defect; the fatal channel (2.1) fixes it.
- Embedding cache: EngineVision hashes image bytes; identical images skip encoding entirely
  (vision.py:452) — burst tests MUST use unique bytes AND varied content.
- Tier machinery: exclusive_land_from_main (batch D2D land, one sync; returns early on enqueue
  error while copies may still be in flight — drain on failure), fill_from_tier (needs status
  distinction), tier_of, peer_gbps ordering. Restoration does NOT release tier copies.
- 4090 spare arena 18.67 GiB ≫ 1.55 GiB encoder arena (one-cycle margin only — see 3.1).
- Modality advertisement automatic when vision is on (server.py:234, service.py:76).
- Links: 5090↔5090 P2P 13.8 GB/s; 4090 chipset 2.8-3.0 GB/s; host H2D ~14.5 GB/s.

## Decisions log

| # | Decision | Date | Rationale |
|---|---|---|---|
| D1 | vision: dynamic (not cpu) for the standard config | 2026-11-17 | daily driver wants the fast path |
| D2 | Preserve-before-lend over floor changes | 2026-11-17 | Codex design review R1 |
| D4 | (pending 0.3) arena vs clamped room under batch | — | engine-math matrix decides |
| D5 | Image capacity-exhaustion = refuse (NOT prompt-loan's warn) | 2026-11-17 | plan review #7: images rare, mmap refill stalls text, no-SSD goal |
| D6 | (pending 3.1) tier-copy ownership/reclamation policy | — | v1 gate per plan review #3 |

## Review log

- v1 plan reviewed adversarially (2026-11-17): 12 findings (7 BLOCKER), verdict "revise before
  implementation". All accepted → this v2. Key changes: fatal channel is now an architectural
  prerequisite with real semantics (was a nonexistent flag); burst tests require unique bytes
  (embedding cache) and verified borrow/restore cycles; spare sustainability promoted from
  follow-up to v1 gate with a churn soak + near-exhaustion test; multi-session active-batch
  validation added; 0.3 uses the engine's admission math; 0.2 isolated in a throwaway boot;
  preservation failure split into copy-failure (drain + refuse/fatal) vs capacity-exhaustion
  (refuse, policy D5); injection battery covers deferred sync errors and partial progress;
  video covers both ENCV branches; regression is ABBA with a frozen baseline; config flip moved
  AFTER Codex review + gate reruns (4.8); modality advertisement verified as automatic.
