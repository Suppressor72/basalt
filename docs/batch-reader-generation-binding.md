# Wrapper debt: bind batch-stream readers to their engine generation

Status: deferred by decision (2026-11-22, after the tier-backed-vision Phase 2 review);
one partial mitigation is merged (queue binding, below). This note records the remaining
defect, why it matters, and the approach, so the work is not re-derived from scratch.

## The defect

serve/engine/process.py restarts a dead engine in place (`ProcessEngine.restart`). Three
kinds of death now do this by design: a crash, the verifier's unrecoverable timeout, and
the engine's own `ERR fatal:` channel (an unprovable restore; see
the vision fatal channel, whose design the implementation record in
implementation.md describes). A request that was STREAMING from a batch slot
when the engine died can, in one narrow window, act on the replacement engine as if it
were its own:

1. Queue re-lookup (PARTIALLY MITIGATED): the slot generator read `self.slot_q[slot]` on
   every token. A client paused at a token yield across a restart would resume on the
   REPLACEMENT's queue for that slot index - hanging forever or consuming another
   request's tokens. Mitigation: the generator binds its queue object once; the dead
   engine's pump has already put EOF (`None`) on that queue, so a reader paused AT THE
   READ errors out. A GAP REMAINS (confirmed by two reviews): the binding happens after
   control release and after the admission token can be yielded, so a restart in that
   window still binds the replacement's queue; and the generator's cleanup path
   (`_release_slot_when_done`) sends through unguarded helpers. Cross-request token
   reads REMAIN POSSIBLE in that window - the full fix is the generation binding below.
2. Stale control writes (PARTIALLY MITIGATED): the generator's INLINE stop paths are
   guarded by process identity (`self.proc is slot_proc`), so those sends cannot reach
   the replacement engine; the cleanup helpers and the admission-token window are NOT
   covered. The shared `slot_busy`/`slot_held` cleanup also remains unguarded ("admission
   state outlives engine processes", process.py:362).

The full trigger needs all of: engine dies mid-stream, the ~30 s restart completes, a new
request admits on the SAME slot index, and only then does the old client's cancellation or
slow-consumer cleanup fire. Impact is bounded: one innocent request ends early or slot
admission state is confused; no weights corruption. Token theft is closed only at the
read loop (fix 1); the admission-window gap in finding 3 leaves it open there.

## The approach

Thread the engine generation through the request lifecycle, extending the idiom the pump
already uses (`self.proc is proc`):

- `ProcessEngine` gains a generation counter, bumped by `restart()`.
- Request admission captures `(proc, generation, slot)` in the request context.
- Every engine write from a request context (`_send` of BSTOP/BGEN/..., slot-state
  mutations in cleanup) validates the captured identity first; a mismatch is a no-op
  logged at debug level (the request's own read path has already errored).
- The batch generator, solo path, and `_take_control`'s epoch machinery (which already
  exists for control handoff) share the same captured identity.

Validation: a dedicated test that streams from two clients, kills the engine mid-stream
(a debug fatal is enough), lets the wrapper restart, admits a new request on the freed
slot, and then cancels the first client - asserting the stale stream errors, the innocent
request completes untouched, and no cross-request token bleed. Then a soak with random
kills under load.

Origin: Codex review finding 4 of the Phase 2 diff (2026-11-22); the full text and
disposition are preserved in the work log kept beside the bench artifacts outside the
repo (the execution plan was folded into docs/vision/). Deferred because the
window predates the vision work (every crash and stall kill had it), the vision work does
not increase death frequency, and the correct fix is wrapper-architecture scope that
deserves its own change and tests rather than a ride-along in the vision diff.
