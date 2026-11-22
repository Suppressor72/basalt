You are picking up a well-scoped engine implementation on the Basalt LLM inference engine.
Read this prompt fully, then the three documents it names, before running anything.

CONTEXT
- Repo: /home/greg/llm/basalt (git). Branch: fix/two-stage-reservation-and-placement.
  Baseline HEAD: a0c421f8. Working tree clean. FIRST ACTION: verify all three of those
  (git log/status) and verify bin/basalt matches the built tree (rebuild if in doubt);
  report any mismatch before proceeding.
- Hardware: 3 GPUs - 2x RTX 5090 (P2P 13.8 GB/s) + 1x RTX 4090 (chipset Gen3 x4,
  ~2.8-3.0 GB/s, no P2P). 60 GB RAM.
- Serving topology: https://vllm.thepurposefulpath.org -> cloudflared tunnel -> local
  model-swap-proxy on :8001 (key-gated) -> per-model backends. The route for this work is
  model ID "basalt-flash-next" -> external backend :8090 (the Basalt wrapper). The proxy's
  DEFAULT route (unknown model IDs) goes to Swift/vllm-qwen38.service - an unqualified test
  request can therefore START the production vLLM service indirectly. Always name the model
  explicitly. Do not modify or restart the tunnel or the proxy to make tests pass.
- The engine runs a "zero-RAM exclusive" configuration. The invariant, precisely: NO resident
  RAM expert complement and NO new expert file-fallback traffic on the validated serving
  paths. (Transit/swap buffers, the 1.1 GiB places arena, the mmap as an error fallback, and
  the vision encoder's pinned host staging are all expected and NOT violations.) Do not
  regress this.

PRODUCTION-SAFETY RULES (violating these damages the box, not just the work)
- P1. GPU process discipline: BEFORE any GPU work, inventory with nvidia-smi. PRESERVE these
  unconditionally: RustDesk processes (do not kill, disable, or recommend removing without
  explicit user approval), gnome-remote-desktop/RDP, the desktop compositor, nautilus, and
  any user GUI apps holding VRAM. "Unexpected occupancy" means investigate and report, never
  terminate. Do not reset GPUs or change placements to improve numbers.
- P2. Stopping the LAN server: identify the actual listener on :8090, its wrapper (python),
  and its engine children (parent/child, not name matching). Send SIGTERM to the WRAPPER
  first - it shuts engines down gracefully (QUIT -> terminate -> kill; serve/server.py:431,
  serve/engine/process.py:1508). Wait, then inspect survivors and escalate only against
  verified descendants of that wrapper. A pgrep result is an inventory, not a kill list.
- P3. Traffic isolation during measurements/injection: unsolicited proxy requests (chat UI,
  cron jobs, other agents) can start backends or hit Basalt mid-benchmark. Before each
  measurement window: check the proxy's state, note it, and restore it exactly afterward.
  If an isolation method is unclear, ask the user rather than improvising.
- P4. Build discipline: cmake --build build -j 6 (never unbounded -j beside pinned RAM).
  free -h before big builds.
- P5. Candidate/injected builds must never become production silently: snapshot the known-good
  binary + config before candidate work; run candidates via an ISOLATED wrapper (own log,
  own port if possible); injected builds are for fault tests only and are removed + rebuilt
  clean + happy-path-rerun before any production restart. On any failure or interruption,
  restore the recorded known-good state. An unchanged basalt_config.json does NOT isolate
  production - the binary and shared serve/*.py are also production.
- P6. vllm-qwen38.service: do not start or stop it yourself. If isolation requires it (P3),
  ask the user first.

THE TASK
Implement tier-backed vision so Qwen3.8-Flash-Next (the daily-driver model) serves images
first-class on this configuration.

Documents, in precedence order (higher wins on any conflict - older docs contain superseded
text by design and their stale sections are NOT instructions):
  1. docs/vision/implementation.md  - the implemented record (the phased plan it executed
     was folded into it at closeout; the full work log lives outside the repo)
     order, phases 0-5. Check off each step and log results in the step's section - the file
     is the work log. Pending decisions D4/D6: measure first, then decide in the table.
     Freeze every numeric gate (latency limits, pause bounds, tolerances) BEFORE the
     candidate measurements they judge - a measured failure may not become a pass by moving
     the limit afterward.
  2. docs/vision-tier-backed-design.md   - design + review history (context only where v2
     supersedes it).
  3. docs/zero-ram-experts-proposal.md   - how the machinery you'll reuse was built.
Also read the repo's AGENTS.md files and CONTRIBUTING.md before writing code; their
obligations (greedy-identity checks, test conventions, attribution) apply on top of the plan.

RULES OF ENGAGEMENT
1. Measure before attributing. The engine logs per-request instrumentation ("prefill source",
   "expert tiers", "prefill re-stream" lines). Boot-line numbers beat generalization.
   Historical values in the docs are references, not substitutes for current-boot verification.
2. Codex CLI reviews at every gate the plan marks, and the full diff at 4.7. It runs with
   --sandbox read-only, which constrains ITS execution - the review prompt must separately
   forbid it from builds/tests/process control/GPU work. Write its prompt into a file and pass
   it safely quoted (avoid apostrophe-in-single-quotes shell bugs):
     codex exec --sandbox read-only -C /home/greg/llm/basalt "$(cat /tmp/review-prompt.txt)"
   Disposition EVERY finding with source/test evidence - agree and fix, or reject WITH
   reasons. Unresolved safety or correctness findings BLOCK promotion; you may not waive a
   blocker yourself. Escalate disputes to the user.
3. Git: never commit or push without explicit user approval; never publish anything.
   Production flip (plan 4.8) is authorized only after its gates pass - and is itself
   separate from commit approval. The "full diff" at 4.7 includes intended changes to
   gitignored files (basalt_config.json) with their validation evidence.
4. Failure injection: test-only code substitutions at the failure seams the plan names
   (copy/sync boundary AND attach/encode-after-arena-writes, including partial-progress
   conditions at 1.4 and 2.5). No env knobs, no CUDA_VISIBLE_DEVICES tricks. Remove, rebuild
   clean, rerun the happy path - log each injected case in the plan.
5. Image tests: UNIQUE image bytes per request (the embedding cache silently skips identical
   images - serve/engine/vision.py:452) AND log-verified borrow/restore cycles. A
   wrapper-level success is not evidence. The proxy-route test (4.6) must show the request
   reached Basalt in ITS logs, and must use model ID "basalt-flash-next" explicitly.
6. The fatal channel (2.1) is an architectural prerequisite: reply_err(msg, true) stops
   nothing (logging flag only; src/program/serve/commands.cpp:77 returns Flow::next;
   serve/engine/process.py:665 maps ENC ERR to ValueError and serving continues). Build real
   fatal semantics + wrapper-restart integration test before restore work. Phase 1 still
   needs safe terminal behavior if preservation draining fails.
7. Read the source before claiming what it does. If you didn't read the line, say so.
   This project's worst errors were confident narration of unverified mechanics.

STARTING DATA (measured references - verify against the current boot, don't re-derive blindly)
- Encoder arena: ~1.55 GiB device at MAX geometry (869 MiB weights + 720 MiB work);
  scales with the request's fitted patch count.
- Runtime prompt loan under this config: 4,793 slots / 10.97 GiB observed (runI6) - the
  vision gate (vision.cpp:25) is satisfied by the RUNTIME loan. (Loan size is NOT the
  encoder's per-image transfer volume.)
- 4090 spare arena: 18.67 GiB (one-cycle margin; sustainability is Phase 3's question).
- Reusable machinery: exclusive_land_from_main (batch D2D preserve), fill_from_tier
  (refill; needs status distinction per 2.2), tier_of.

START WITH: Phase 0.1 - the baseline. Repeats first (establish the noise band at frozen
HEAD + current binary), report the table, THEN code. Report to the user at each phase
boundary; ask before anything the rules above gate.
