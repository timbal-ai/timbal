# RFC: resuming paused calls when the trace store redacts their arguments

Status: **draft, for a decision**.
Written against #402 at `a8c2d0d3` (frozen after seven review rounds) and `main` at `85367a0a`, on 2026-12-11.
Follow-ups already filed from #402 are in #406.

## Decision in brief

#402 makes resuming safe when a trace redactor masks a waiting call's arguments: the call runs as the model made it
in the process that paused it, and is refused anywhere else. It was frozen after seven review rounds, every one of
which found a real bug. Two things in its design produced almost all of them:

1. **It decides about a call before the call's own gate runs, so it carries a second claim mechanism.** Approval
   claims on `main` are made at each gate, in the order calls run. #402 has to give a call back or refuse it before
   anything runs, so it claims cards up front. Every place where the two mechanisms disagree is a bug.
2. **What a process holds in memory splits every case in two.** Each way of resuming behaves one way in the process
   that paused the turn and another way everywhere else.

This RFC proposes:

- **Option B, sealed arguments (recommended):** store each waiting call's arguments encrypted under a deployment key,
  next to the redacted trace. Any worker with the key resumes the call as made, through the normal gate. Without a
  key, a changed call is refused everywhere, and there is no process memory at all.
- **Option A, let the gate decide:** keep #402's process memory, but move both "give back" and "refuse" into the
  call's own execution, so its gate's claim is the only one. This is the fallback if sealed storage is not acceptable.

Either way, merge #402 first. A safe refusal is far better than `main`, which runs tools on placeholders. Nothing is
published from `main` until 3.0, so changing #402's behaviour later breaks no released user.

The decision needed: **may a deployment store gated calls' arguments encrypted in its trace store?** Yes means B. No
means A.

## The problem

A resumed turn runs its waiting tool calls with the arguments it reads back from the tracing provider. With a
`_trace_redactor`, those are the placeholders (`card="[REDACTED]"`), and two things go wrong on `main`:

- The approval id hashes the call's path, arguments and binding (`runnable._approval_id_for`), so it no longer matches
  the card the person answered. They are asked again.
- Once approved there, the tool runs with `card="[REDACTED]"`.

This affects every way of resuming: `parent_id` + `resume=`, HTTP `/run` and `/stream`, a durable `ChatSession`, a
`suspend()` question, a slash command, and a caller's own `messages=`.

## What #402 does, and what it costs

**Design.**

- `Agent._note_pause` holds each waiting call's input as made in process memory: `state/waiting_calls.py`, `_HELD`,
  the latest 1,024 turns and at most 64 MiB, emptied in a forked child.
- The provider compares what it stores with what was made. It writes the ids of the changed calls on the stored
  `paused_calls` record (an `as_stored` section), never a value.
- At the resume, a changed call is given back as made where this process holds it. Anywhere else it is refused with
  `reason="arguments_redacted"`.
- Every answer a refusal or a stop acts on is claimed first.

**Size.** About 4,000 added lines: 2,756 in `test_trace_redaction_resume.py`, 617 in `core/agent.py` (now 7,530
lines), and 420 in `state/waiting_calls.py`. The perf gate is flat (largest change +0.12%).

**Review history.** Each round was an independent review given the code and the case list only. Each confirmed
finding was fixed with a test that fails on the commit before.

| Round | Tests added that fail before the fix | Confirmed findings, from round 5 on |
|---|---:|---|
| 1 (PR comments) | 40 of 43 | |
| 2 | 38 | |
| 3 | 10 | |
| 4 | 11 | |
| 5 | 11 | A `Cancel` for an unchanged call stopped the run unclaimed; a command claimed under its own call id, not its step's gate key; a command whose claim failed went on to a model call; a run answering only a question was refused like a new prompt |
| 6 | 6 | A call with two cards kept one claimed after losing the other; a call refused elsewhere left its unanswered card free, so it later ran |
| 7 | 2 | A run that stopped before its batch kept the claims it won |

All but one of the findings from round 5 on (the question-only resume) are disagreements between #402's up-front
claims and the gates' own. Round 6 also added a provider method, `release_approval`, which exists only so that
up-front claims can be taken back. The pattern is not new: #326 and #334 (MCP connections across event loops) and #341
(the durable session inbox) were each frozen with review rounds still finding narrower interleavings.

**What it does not do.** On a deployment with several workers, a resume that lands on another worker is refused. #402
makes that case safe; it does not make it work. The docs tell deployments to keep gated tools' arguments out of
redaction, which defeats the point when those arguments are what needs redacting (card numbers, account ids).

## Option 0: do not redact what a resume needs

Leave #402 as it is and document an exemption: a redactor never touches waiting calls' inputs.

Rejected as the answer. The arguments of gated tools are often exactly the sensitive values (the card being charged,
the account being deleted). An exemption means storing them in clear.

## Option A: let the gate decide

Keep #402's process memory and its `as_stored` sections. Move the decision about each changed call into the call's
own execution, at the point where its first approval gate would run.

**Design.**

- **Given back (held here):** restore the input before the batch, as #402 does now (`_put_as_made`), then run the call
  normally. Its gates compute the same approval ids and claim exactly as on `main`, in the order calls run. No
  up-front claim.
- **Refused (not held, or the record cannot place it):** do not answer it before the batch. Run it through
  `_multiplex_tools` like any call, with a marker on its span. A check in `Runnable._stream` sees the marker. It
  claims the cards the record says the call waited on (ids from `waiting_on`, never recomputed from the placeholder),
  and ends the call with `arguments_redacted` without running its handler.
  - **Where the check sits:** right after the turn's admission and session data, before `_resolve_input_params`.
    Everything after that point can end the call before the cards are claimed, leaving them free for a later resume:
    validation, which a placeholder can fail (`amount: int` stored as `"[REDACTED]"`); the `tool_args` rails; the
    approval gate's own fast path; and `pre_hook`.
  - It must run for any runnable, not only one with a gate: a call that waited on a `suspend()` question has none.
  - A lost claim ends the call `approval_already_claimed`, which the agent already handles after the batch.
  - A `Cancel` among those cards ends it `cancelled`, which the agent already turns into a stop at the event.
- **Slash commands:** the same marker on the command's span. The command branch keeps no claims of its own. A command
  given back runs from its recorded call's input (`_recorded_command_input`), as in #402. `main` parses the user's
  message again, which the redactor may have masked.
- **Claims that cannot be made:** handled by the gate's existing failure path (`ApprovalStateUnreadable`).

**What goes away.** The batch-wide claim loop and the pre-batch stop over every card of the turn: `_claim_answers`,
`_claim_or_unreadable`, `_unreadable_claim_event`, `_let_go_unacted`, the claim in the command branch, and most of
`_stop_answer` / `_answers_of_refused`. The four helpers alone are about 100 lines of `agent.py` (lines 5231–5332 at
`a8c2d0d3`), plus the claim and stop code in the resume loop and the command branch.

**What stays.**

- The process memory and its limits, the here/elsewhere split, the `as_stored` sections, `stored_inputs` and
  `NOT_READ`.
- One residual, for a refused call that waited on several cards (a sub-agent or a workflow refused as a whole): it
  still claims several cards at one point. So all-or-nothing with `release_approval` stays for that case alone,
  unless that refusal claims one key per call.

**Behaviour changes from #402.**

- A `Cancel` stops the run at its event, as on `main`. Calls of the batch already running may finish. #402 instead
  stops before anything of the batch runs.
- A refusal shows up as the call's own START and OUTPUT events instead of a synthetic result.

**Risk.** The check sits in the path every runnable shares, so it must cost nothing when the marker is absent (the
perf gate measures `tool_call` and `workflow_fanout`).

## Option B: sealed arguments (recommended)

Store each waiting call's arguments encrypted next to the redacted trace. Any process with the key can then resume the
call exactly as made, and the redacted path differs from `main` in one step: putting the arguments back.

**Design.**

- **Sealing.** At `_note_pause`, the agent seals each waiting call's input, and a paused slash command's recorded
  input, with AES-GCM:
  - Key: `TIMBAL_SEAL_KEYS`, a list of `id:key` pairs; the newest seals and all of them open, so keys can be rotated.
    Or `TracingProvider.configured(_seal_keys=...)`.
  - Associated data: run id, agent span call id, tool call id and occurrence, so a sealed value cannot be moved to
    another call or another run.
  - `cryptography` is already installed with every timbal install (through `mcp` → `pyjwt[crypto]`); it should become
    a declared dependency.
- **Storage.** Sealed values go on the pause record: `paused_calls.sealed = {key_id, calls: {tool_call_id: [token |
  null per occurrence]}}`.
  - `_redacted_trace` lifts `sealed` out before the redactor runs and puts it back after. No guardrail sees it (a
    secrets rail would flag long base64), and a redactor cannot damage it.
  - Exporters get the span without it, by default.
- **Resume, any process with the key.** For each waiting call whose stored input is what the store holds
  (`stored_inputs`, as in #402), open its sealed value and put it back. From there everything is `main`: the same
  approval id, the gate's own claim, the same grant key. A caller's own history whose input differs runs as given, as
  now.
- **Slash commands, the one exception to `main`.** A command taken back out (`_reopen_command`) runs from its recorded
  call's input, opened, as #402 does (`_recorded_command_input`). `main` parses the user's message again, and that
  message is what the redactor masked, so parsing it would run the command on the placeholder.
- **Fails closed.** In all of these cases the call is refused with `arguments_redacted`, everywhere, through option
  A's refusal check:
  - no key configured;
  - an unknown key id;
  - a token that was cut, for example by the platform's `_shrink` after a 413;
  - a token that was changed (the authentication tag fails).

**What goes away, compared with #402.**

- The process memory: `_HELD`, its limits, `made_in`, the fork handling, and the here/elsewhere split.
- All up-front claims and the pre-batch stop: opened calls run through their gates, and refusals use option A's
  check.
- `release_approval`, except where A still needs it. A refused call that waited on several cards (a sub-agent or a
  workflow refused as a whole) claims them at one point. It keeps all-or-nothing with `release_approval`, unless open
  question 4 settles on another rule. Under B this happens only where no key opens the call.
- The `as_stored` sections stay. They are written by the provider, hold ids only, and tell a keyless resume which
  calls to refuse.

**Behaviour changes from #402.**

- Several workers: a resume on any worker with the key runs the call as made. On #402 it is refused.
- No key: a changed call is refused in the process that paused it too. On #402 it runs there. Nothing has shipped
  with #402's behaviour, since `main` publishes nothing until 3.0.

**Data handling. This is the decision.**

- **Who can read the arguments.** Anyone who has both the trace store and the key. The rest of the trace stays
  redacted; only waiting calls' arguments are sealed.
- **Personal data.** Encrypted personal data is still personal data. A deployment that redacts for compliance has to
  accept storing it encrypted, for as long as the paused run's trace is kept.
- **Erasure.** A sealed value stays in the paused run's stored trace after the resume, because providers do not
  rewrite a run when another run continues it. Options:
  - crypto-shredding by rotating keys;
  - a per-run data key, wrapped by the deployment key;
  - an expiry inside the token, after which it is not opened.
  Any of these can come later.
- **Size.** The ciphertext reveals the arguments' length, and adds about a third of their size to the stored record,
  for waiting calls only.
- **The platform.** Needs a key per app from its secrets store, and must keep `sealed` through `_shrink`: a cut token
  only fails closed.
- **Out of scope.** The approval id is still an unsalted hash of the raw arguments (#406). Sealing does not change it.

**Effort.** Larger than A: sealing and opening, key configuration, redaction lifting the sealed field out, exporters,
plus option A's refusal check, and then deleting #402's process memory and up-front claims. It ends with less code than
A. The gate's claim is the only mechanism, apart from multi-card refusals.

## Comparison

| | #402 as merged | A: gate decides | B: sealed arguments |
|---|---|---|---|
| Resume on another worker | Refused | Refused | Runs as made (with the key) |
| Resume in the same process | Runs as made | Runs as made | Runs as made with the key; refused without |
| Claim mechanisms | Gate's plus up-front | Gate's (plus multi-card refusals) | Gate's (plus multi-card refusals, keyless only) |
| Process memory | Yes | Yes | None |
| `release_approval` | Needed | Multi-card refusals only | Multi-card refusals only, unless question 4 drops it |
| Values stored | Ids of changed calls | Same | Arguments, encrypted |
| New configuration | None | None | Seal keys |
| Main open question | None | `Cancel` semantics | Storing encrypted arguments |

## Recommendation

1. Merge #402 as it is.
2. Decide whether a deployment may store gated calls' arguments encrypted in its trace store.
3. If it may, build B in this order:
   - option A's refusal check, without process memory, so keyless deployments refuse everywhere;
   - then sealing and opening;
   - then delete `waiting_calls`' holding and the up-front claims, and `release_approval` if question 4 lets it go.
4. If it may not, build A.
5. Either way, agree the case list and a merge bar before the first review round: the rule #341 and #402 were frozen
   with at the end (only the PR's own regressions block; everything else goes to an issue).

## Open questions

1. Is storing encrypted arguments acceptable, and who holds the key on the platform?
2. Without a key, should the process that paused a turn still give its calls back (#402's behaviour)? Keeping it
   keeps the process memory and the two-behaviour split. Dropping it is what makes B simple.
3. Under A or B: a `Cancel` stops at its event (as on `main`), or before anything of the batch runs (as in #402)?
4. A refused call that waited on several cards: claim them all or nothing (with `release_approval`), or claim one key
   for the call? One key per call only protects the call if every gate inside it also checks that key, so it is not
   free either. Under A and B alike, this is what decides whether `release_approval` stays.
5. Should exporters ever receive the sealed field, for example to replicate traces to a second store that resumes runs?
