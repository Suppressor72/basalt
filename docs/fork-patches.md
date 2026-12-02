# Fork patches: what differs from upstream, and why

This fork carries local patches on top of jesdga95/basalt `main`. Commits and files do not separate
them (several share the same source files), so this index is the list: one section per patch with
what it changes, why it exists, how it switches on, where it lives, its evidence, its upstream
status and its open items. The design and measurement records stay in each patch's own doc; this
page only points at them.

- A commit that adds or changes a patch updates its section in the same commit.
- An upstream status changes only with a PR link or a stated reason.
- Work logs and review transcripts stay outside the repo.
- To learn whether a behaviour is ours: `git grep -n "<text>" origin/main -- src serve`. No hit
  means the fork added it; a hit means upstream has it (`git diff origin/main -- <file>` to compare).

Status: **live** in production here · upstream **merged** · **PR open** · **candidate** (worth
submitting, not yet submitted) · **fork-only** (not meant for upstream as it stands) · **not built**.

## At a glance

| # | Patch | Switched on by | Upstream |
|---|---|---|---|
| 1 | Several exclusive expert tiers | `--peer-device` | fork-only |
| 2 | Cold-tail placement | `--peer-cold-tail` | candidate |
| 3 | Tier landing and the K/V budget | `--peer-landing`, `--kv-max-mib` | candidate, gates open |
| 4 | Zero-RAM expert operation | automatic with 1-3 | fork-only by design |
| 5 | Fast-pair prompt split beside a slow tier | automatic | candidate, unmeasured |
| 6 | Tier-backed vision | `--vision dynamic` (upstream's flag) with 1-4 | slice merged (PR #576) |
| 7 | Engine correctness fixes | always on | candidates (the publish, first) |
| 8 | Wrapper: fatal channel, batch readers | automatic | slice merged (PR #576) |
| 9 | Wrapper: a K/V room refusal is retryable | automatic | candidate (upstream #148) |
| 10 | Backports | - | already upstream |
| 11 | Designed, not built; not yet audited | - | - |

The four engine flags this fork adds (`--peer-device`, `--peer-cold-tail`, `--peer-landing`,
`--kv-max-mib`) are all off by default. Patches 5, 7, 8 and 9 have no switch.

## 1. Several exclusive expert tiers

- **What:** `--peer-exclusive` with more than one expert tier: each tier's experts live only in
  its VRAM, with ownership, placement and refills across tiers.
- **Why:** it lets every expert live in GPU memory on three cards, which patch 4 needs.
- **Where:** `src/core/peer_experts.cpp`, `src/models/qwen4exp/load/resident_plan.cpp`,
  `src/models/qwen4exp/serve/{tiers,kv,prompt}.cpp`, and the check in
  `src/models/qwen4exp/cli/options.cpp` by which upstream refuses a second tier.
- **Read-ahead:** the decode path queues file read-ahead for the experts the plan assigns to the CPU
  (`read_ahead_ids`, `src/models/qwen4exp/decode/read_ahead.hpp`, once every entry knows where it runs); the
  expert source skips the copies it holds in RAM. It used to queue every routed id that the main card and the
  first tier did not hold, which with further tiers asked for the file copy of experts a further tier serves.
- **Upstream:** fork-only so far. Upstream refuses `--peer-exclusive` with more than one peer card
  ("--peer-exclusive runs with one peer card").
- **Open:** entangled with 3 and 4; no separable slice identified.

## 2. Cold-tail placement

- **What:** the slowest card takes only the coldest-ranked experts; the faster cards keep the rest.
- **Why:** a slow card holding hot experts taxes every decode window. Measured on the exclusive
  configuration without it: decode about 55% slower.
- **Upstream:** candidate. The roadmap's own rule: propose it as a placement policy derived from
  measured cost, not as a knob, because the rulebook keeps one fast path. No help or config-table
  entry yet.
- **Doc:** docs/multi-tier-decode-roadmap.md (Fix 2).

## 3. Tier landing and the K/V budget

- **What:** spare slots on each tier take the experts that K/V growth pushes off the main card,
  copied before the slot is destroyed; `--kv-max-mib` caps the sessions' K/V together.
- **Why:** with no RAM copy (patch 4) a displaced expert needs a home, and the budget keeps
  displacement within what the spares hold. Upstream needs no such cap: its RAM copy absorbs
  displaced experts, so its only limit is the expert cache's floor.
- **Where:** the preservation walk `preserve_on_tiers` (serve/expert_residency.hpp) over
  `exclusive_land_from_main` and `reclaim_duplicates` (peer_experts.cpp), called from `kv_fit`
  (kv.cpp), the lend path (prompt.cpp) and the image encoder (vision.cpp); `cache_regrow` (kv.cpp).
- **Evidence:** the fix 6 record (the landing A/B; 2 GPUs against 3); the vision churn soak
  (33 of 33 requests, 54 reclaims, greedy output unchanged).
- **Upstream:** candidate. Its own gate list is open: greedy parity with the flag on and off, ABBA
  repeats, the spare-exhaustion path, sleep/wake and prompt-loan interaction.
- **Open:** docs/fix6-tier-landing-proposal.md is gitignored (533 lines); fold its durable content
  into a tracked doc. The budget is shared by every conversation, so concurrent long sessions are
  refused together (patch 9 makes that retryable). The elastic K/V offers every displaced expert
  to the tiers, including ones a tier already holds, so it can land a second copy of an expert
  into a spare slot; the prompt loan and the image encoder skip those. Not changed with the walk:
  it moves placement on the success path and needs its own measurement.

## 4. Zero-RAM expert operation

- **What:** no RAM copy of the experts. With every expert on the GPUs, the RAM complement and the
  lend region are not allocated; lent, evicted and regrown slots refill from the tiers.
- **Why:** frees about 23 GiB of RAM on this machine.
- **On:** automatic once patches 1-3 put every expert in GPU memory.
- **Cost:** long-prompt prefill runs at about half the speed of the RAM-complement build, and two
  thirds of tier traffic is experts re-streamed per chunk.
- **Upstream:** fork-only by design; it depends on patches 1-3.
- **Open:** the prefill remedy is not chosen (step 2 of the doc).
- **Doc:** docs/zero-ram-experts-proposal.md.

## 5. Fast-pair prompt split beside a slow tier

- **What:** adding a capacity card does not remove the fast pair's eligibility for the prompt split.
- **Upstream:** candidate, unmeasured: no isolated measurement that would change upstream's default.
- **Open:** the commit range and the upstream behaviour it differs from were not re-verified for
  this index.
- **Doc:** docs/multi-tier-decode-roadmap.md (Fix 4).

## 6. Tier-backed vision

- **What, why, evidence, open items:** docs/vision/implementation.md.
- **Upstream:** the wrapper slice is merged (PR #576). Preserve-before-lend and duplicate
  reclamation depend on patches 1 and 3: fork-only as they stand. The walk itself is shared
  with the elastic KV and the prompt loans (patch 3).
- **Leftovers of the tier walk:** what no tier could take (a tier opens no spare slots with
  one tier card) keeps a RAM home for the length of the loan (`QfnRuntime::experts_to_homes`,
  fork-only); never the file.

## 7. Engine correctness fixes
These change no policy; each closes a path that could serve stale bytes as an expert or keep
serving on a cache that cannot be trusted. All were found by review or by test during the vision
work and the residency work.

- Residency is published only after its copies are proven: `cache_regrow` and the K/V shrink
  site publish after their syncs (kv.cpp); a wait for the adaptive copies that fails marks the
  engine fatal before anything it would have proved is published (`copies_proven`).
- A residency table copy that fails ends the engine: `res_publish` logs and marks the runtime
  fatal at every publish, and each window's entry refuses a fatal runtime (`untrusted`,
  state.hpp). The verifier's own tables the same (`tables_untrusted`): their sync advances its
  shadow before the copy is proven, so a failed one would never be uploaded again.
- A failed adaptive-swap copy is never published (`xq_failed`, tiers.cpp).
- A tier slot's capacity is checked at every placement (`slot_capacity`, peer_experts.cpp); slots
  are sized per layer.
- A failed wait on a recorded tier event prevents publication of the copies that wait would prove.
- A promotion's handoff says how it ended (`Reassign`, `PeerExperts::reassign`): a victim its tier
  held all along gives back its place of the swap arena once a GPU holds it and nothing reads the
  place (`places_return`, serve/expert_residency.hpp, a CPU test); a place outside the arena stays.
  The same for an expert back in a slot (the K/V regrow, the VRAM command's regrow, a prompt's or an
  image's refill) or landed on a tier. After a swap copies an expert from RAM, it returns that expert's place if it belongs to
  the swap arena or the swap took a place for the displaced expert.
  Nothing takes an expert a tier is still bringing in, whose place that refill reads: not a swap, not
  the K/V regrow, not a second refill of it. A refill whose event was not recorded (`reassign`,
  `issue_pending`) is proven by a drain of the stream instead; when that fails too the engine ends,
  and `issue_pending` latches the tier as well, as it does when an adaptive event on the main card
  cannot be recorded.
- The file read-ahead worker issues hints for ranges the decode callback selected and reads nothing of
  the residency table, which the main thread writes between windows (`advise_cpu`, `AdviseWorker`).
- An unproven copy or wait ends the engine on the VRAM and the image paths too: a wait that fails after a
  failed copy into a RAM home (`experts_to_homes`), a failed device-wide wait at the start of the VRAM
  command and of the image encoder, and any failed registration, copy or wait of the VRAM command's
  refill. That refill claims one expert and one slot once, and publishes its residency only once its
  copies are proven (`vram_command`). The VRAM and SLEEP/WAKE dispatch and the image encoder answer
  `ERR fatal:` when the runtime is untrusted.
- The preservation of experts on the tiers is one walk with a CPU test
  (serve/expert_residency.hpp, tests/program/expert_residency_test.cpp): tier order, leftovers,
  the bounded wait for a failing tier's copies, and no forgotten copy outside a caller's
  quiet point.
- **Evidence** (the zero-RAM exclusive configuration, against the build before these):
  greedy identity (tools/greedy_identity.py, every token, the tiers placed alike); image
  embeddings byte-identical; 16 churn rounds (deep prompt, image, text) all answered right; three
  fault injections - a publish failing at a prompt loan, a K/V landing failing after one copy was
  queued, a table sync failing mid-reply - each a clean refusal or a fatal exit with no token
  served after it, then a fresh engine. Decode windows unchanged on the deterministic fixture. With one
  GPU and an elastic cache: a VRAM shrink and regrow (10,851 to 10,057 to 10,714 slots; 2,238 experts
  moved to RAM homes, 654 released) with ten probes identical before and after, and four more fault
  injections (a RAM-home copy with its cleanup wait, the encoder's and the VRAM command's device-wide
  wait, a refill copy), each a fatal exit and a fresh engine on the next request.
- **Open:** the walk's failure drain has a deadline that was never reached in validation; the
  batch turn's K/V work runs before the engine's busy mark, so a hang there is bounded only by
  the server (older than this change).
- **Upstream:** candidates, each a small adaptation to upstream's layout. The publish is the
  first to propose: upstream's `res_upload` returns nothing, so none of its call sites can see
  a failed copy, and its verifier sync is a warning. It needs the fatal channel with it
  (patch 8), which upstream lacks on both sides. The read-ahead worker is upstream's shape as well
  (it calls back into the source from its thread). The walk depends on patches 1 and 3. The
  pending-event item sits on paths that the zero-RAM configuration does not reach:
  code-verified only.

## 8. Wrapper: fatal channel and batch readers

- **Fatal channel:** an engine command that finds the runtime untrusted prints `ERR fatal:`, exits
  without the graceful flush, and the server restarts a fresh engine (`Flow::fatal`;
  `FATAL_PREFIXES` in serve/engine/process.py). Fork-only: its callers are the tier restore paths.
- **Batch readers:** a batch stream's read loop is bound to its engine's queue and process.
  Partial: the admission window and the cleanup paths are still open
  (docs/batch-reader-generation-binding.md).
- **Upstream:** merged slice: retiring the engine on an encode timeout, per-run death diagnostics,
  and reaping an ended engine before the free-VRAM check (PR #576).

## 9. Wrapper: a K/V room refusal is retryable

- **What:** both refusals that say there is no room for a request's K/V now (the budget; the expert
  cache's floor) raise `KvBusy`: a 503 before a stream opens, and inside a stream an error event
  that says to send the request again (`overloaded_error` on the Anthropic API).
- **Why:** the engine has already taken other sessions' spare cells and parked idle conversations;
  what remains is held by sessions decoding now. Reported as a generic engine failure, clients
  treat it as final.
- **Upstream:** candidate. Upstream has the cache-floor refusal and reports it the same way; a user
  hit it in upstream #148.
- **Open:** not confirmed that a client retries the in-stream error on chat completions. The 503
  for a request that is not streamed is certain.

## 10. Backports

Already upstream; drop them at the next sync: sampling-stream ordering (upstream 4add2c5b), the
grammar dead end (8769d6ba), `/slots` (50b45d13).

Follow-on that is not upstream: the batch path emitted the refused token before the terminal
error; corrected locally in 79c071e42. Candidate; not re-verified on current upstream.

## 11. Designed, not built; not yet audited

- A bounded RAM duplicate of the slow tier's streamed experts: reviewed, rejected as written, not
  implemented (docs/slow-tier-duplicate-design.md).
- Roadmap items with no status confirmed here: service-cost weighting (Fix 3), sparse participation
  (Fix 5); reservation ordering (Fix 1) was partly refuted by a control experiment.
- The rest of the local history (about 2,700 commits by hash) is not classified here, nor are the
  eight flags upstream has that this fork lacks.
- The verifier's table sync advances its shadow of the device before the copy is proven (upstream
  code, decode/verify/expert_plan.cpp): a failed upload is never retried. Not changed here; the
  publish (patch 7) ends the engine on the failure instead. Candidate.
- Not audited: a restarted engine's automatic RAM budget follows the memory free at that moment, and one
  greedy probe's reply changed with it across restarts, on the build before these as on the new one.
