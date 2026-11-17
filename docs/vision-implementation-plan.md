# Vision on the Daily-Driver Config — Implementation Plan & Work Log

Model: Qwen3.8-Flash-Next UD-IQ4_XS (Basalt, 3-GPU exclusive zero-RAM)
Branch: fix/two-stage-reservation-and-placement
Design doc: docs/vision-tier-backed-design.md (+ Codex review appended there)
This file: the step-by-step plan, checked off and annotated AS WE WORK. Every validation
result, deviation, and finding gets logged here in the section for its step.

Status legend: [ ] pending · [~] in progress · [x] done · [!] blocked/needs decision

---

## Phase 0 — Baseline capture (before any code)

- [ ] 0.1 Text-only regression baseline on current HEAD (bfd49cb2): conv/struct/prose + pp16384/pp65536,
      single pass, note power limit. (Reference table for V3.)
- [ ] 0.2 Boot with `vision: dynamic` added but NO engine changes; send one image; capture the
      as-is behavior: encode time, restore path (blob/mmap), file-read counter delta, RSS delta.
      This is the "before" measurement that proves the fix matters.
- [ ] 0.3 Measure the arena slot need vs the active-batch cap (R5): from the boot log + encoder
      geometry (arena 1.55 GiB / max_blob), compute slots needed; compare kLendCapDecoding=1216.
      DECISION POINT: if arena > cap under batch_on(), vision refuses under load — we need a cap
      exception for ENC or accept refusal as backstop. Record the decision here.

## Phase 1 — Preserve-before-lend (design A, review R2)

- [ ] 1.1 Implement: in enc_command (src/models/qwen4exp/serve/vision.cpp), after KV give-back
      and final `first`, BEFORE the p.lent collection loop (~:184): gather lend_out (host_res >=
      first), exclude tier-resident (tier_of >= 0) and RAM-home (src.has_resident) experts, land
      the rest via exclusive_land_from_main fastest-tier-first (peer_gbps order). Model on
      prompt.cpp's lend landing (which also excludes split.again retakes — N/A here, no retakes).
- [ ] 1.2 Failure semantics (R2): preservation copy failure ABORTS the encode before any
      host_res clearing or attach; original slots intact; reply_err. Log line on leftover
      unpreserved experts (tier spares exhausted) — warn + proceed only if they have a RAM home,
      else abort (mirror the prompt-loan invariant).
- [ ] 1.3 Build clean; log build hash here.
- [ ] 1.4 Validate: boot, image request; engine log shows tier landings before the borrow;
      `expert tiers: ... files 0 blobs`; correct answer. Log observed preserve time + landed
      count here.

## Phase 2 — Transactional restore-from-tiers (design B, review R3+R4)

- [ ] 2.1 Status-distinguished refill (R3): extend fill_from_tier (or add fill_from_tier_ex)
      returning {sourced: tier|host, ok: bool} so "no tier holds it" (legit host fallback) is
      distinct from "tier copy failed" (must surface as error, never silent mmap).
- [ ] 2.2 Rewrite the restore loop in enc_command: for each lent (i, slot): tier D2D via
      adapt_stream when a tier holds i; else host fill_slot_queued (stream 0). Track both.
- [ ] 2.3 Transactional commit (R4): after issuing all refills — sync BOTH streams
      (adapt_stream + sync_queued), THEN assign host_res for all entries, res_upload(), THEN
      clear p.lent. On any copy failure: drain, sync, publish what completed, and return a
      FATAL error state (reply_err with the engine-stopping flag — never continue serving with
      a half-restored cache). Verify enc_command's error channel supports this (it returns void;
      check the reply_err(true) fatal path used by today's refill failure).
- [ ] 2.4 Attach-fail path (R4): confirm the existing flow still restores (attach-fail already
      falls through to detach + restore); preserve that structure with the new restore.
- [ ] 2.5 Build; validate: image request; restore visible in log (D2D fills, ~0 file reads);
      decode resumes cleanly after. Log restore time + per-source counts here.
- [ ] 2.6 Failure injection: force one tier copy to fail (temp hack or env flag) → assert the
      fatal path fires, engine does NOT continue with partial residency. Remove the hack.
      Also inject a fill_slot_queued failure. Log results here.

## Phase 3 — Spare lifetime & video (review R6+R7)

- [ ] 3.1 DECISION (R6): retained tier copies after restore (default: retain — restoration does
      NOT release tier residency, peer_experts.cpp:967). Monitor spare depth across a 10-image
      burst; if spares drain materially, implement release-on-restore (D2H cost per image) as a
      follow-up. Record decision + observed drain here.
- [ ] 3.2 Video (ENCV): confirm the preprocess-during-decode window (vision.cpp:97) hits the
      same preserve/restore path; run one video request; log behavior. Patch if it has a
      separate borrow path.

## Phase 4 — Config flip + validation battery (review R8)

- [ ] 4.1 Add `vision: dynamic` to basalt_config.json models[0] (THE standard config change).
- [ ] 4.2 V1 single image: correct content answer; encode < 1s class; full phase timing
      (preserve + encode + restore), not just ENC OK.
- [ ] 4.3 V2 interleaved: deep prompt (KV pressure) + image in one session; no refusal; answers
      correct; engine stable.
- [ ] 4.4 V3 regression: conv/struct/prose + pp within noise of 0.1's baseline (machinery is
      image-request-only).
- [ ] 4.5 V4 burst: 10 images back-to-back; file reads ~0; RSS flat; spare depth recorded.
- [ ] 4.6 Text decode AFTER vision traffic: confirm retained tier copies didn't degrade decode
      placement (compare tg numbers pre/post burst).
- [ ] 4.7 Codex final review of the full diff; address findings; only then declare the standard
      config live in this file.

## Phase 5 — Closeout

- [ ] 5.1 Update docs/vision-tier-backed-design.md status → implemented.
- [ ] 5.2 Update the model-swap-proxy route comment (basalt-flash-next now vision-capable) and
      any client docs (ZCode/Cursor: input modalities).
- [ ] 5.3 Commit log: final commit hashes + brief summary table here.

---

## Reference facts (verified 2026-11-17)

- Pack: vision/mmproj present (27 layers, width 1152, FFN 4304, out 2560); vision/text_vocab present.
- Encoder arena: 869 MiB weights + 720 MiB work (4096 merged tokens / 16384 patches) = 1.552 GiB
  device arena (encoder_cuda.cu:117/147/232; preprocess.hpp:25).
- Encoder borrows tail expert-cache slots at encode time; restores after; zero idle VRAM by design.
- Runtime prompt loan under zero-RAM: 4,793 slots / 10.97 GiB observed (runI6) — the encoder's
  gate (vision.cpp:25) is satisfied by the RUNTIME loan, not the startup lend region.
- Today's restore: srcp->blob() per lent expert (vision.cpp:~228) → mapped_blob → page cache/SSD
  under the places-only complement. Today's refill-failure path leaves partial state and serving
  continues (void return) — pre-existing upstream defect, fixed here (R4).
- Tier machinery available: exclusive_land_from_main (batch D2D land, one sync), fill_from_tier
  (D2D refill; needs status distinction R3), tier_of, peer_gbps ordering.
- 4090 tier spare arena: 18.67 GiB (runI6 log) ≫ 1.55 GiB encoder arena.
- Links: 5090↔5090 P2P 13.8 GB/s d2d; 4090 chipset 2.8-3.0 GB/s; host H2D ~14.5 GB/s.

## Decisions log

| # | Decision | Date | Rationale |
|---|---|---|---|
| D1 | vision: dynamic (not cpu) for the standard config | 2026-11-17 | daily driver wants the fast path; cpu encoder is boot-time alternative, not fallback |
| D2 | Preserve-before-lend over floor changes | 2026-11-17 | Codex R1: min(floor, first) is the real opening; preserve is sufficient + proven pattern |
| D3 | (pending 3.1) retain vs release tier copies after restore | — | default retain; burst data decides |
| D4 | (pending 0.3) arena vs 1216-slot batch cap | — | measurement decides: exception vs refusal backstop |
