# RFC: resuming paused calls when the trace store redacts their arguments

Status: **deferred to 3.0**, as workstream 4 (resume state) of `rfcs/3.0-consolidation.md`.
Written against #402 at `a8c2d0d3` (frozen after seven review rounds) and `main` at `85367a0a`, on 2026-12-11.
Revised on 2026-12-12: what other frameworks do, options C and D, measured costs, and backend changes. Later the same
day, #402 was closed without merging, and this decision moved into the consolidation RFC.
Follow-ups already filed from #402 are in #406.

## Decision in brief

#402 made resuming safe when a trace redactor masks a waiting call's arguments: the call runs as the model made it
in the process that paused it, and is refused anywhere else. It was frozen after seven review rounds, every one of
which found a real bug, and then closed without merging: about 1,000 lines of production code and a new provider
method, for a case no deployment reports. Two things in its design produced almost all of them:

1. **It decides about a call before the call's own gate runs, so it carries a second claim mechanism.** Approval
   claims on `main` are made at each gate, in the order calls run. #402 has to give a call back or refuse it before
   anything runs, so it claims cards up front. Every place where the two mechanisms disagree is a bug.
2. **What a process holds in memory splits every case in two.** Each way of resuming behaves one way in the process
   that paused the turn and another way everywhere else.

Underneath both: Timbal resumes from its trace store, so a redactor meant for observability also redacts the state a
resume needs. None of the frameworks surveyed below does that: they keep the state they resume from apart from the
traces they mask.

This RFC proposes:

- **Option B, sealed arguments (recommended):** store each waiting call's arguments encrypted under a deployment key,
  next to the redacted trace. Any worker with the key resumes the call as made, through the normal gate. Without a
  key, a changed call is refused everywhere, and there is no process memory at all.
- **Option A, let the gate decide:** keep #402's process memory, but move both "give back" and "refuse" into the
  call's own execution, so its gate's claim is the only one. This is the fallback if sealed storage is not acceptable.
- **Option D, keep secrets out of the model's calls (a complement):** for card numbers and credentials, the model
  passes a reference and the tool resolves it when it runs, so nothing in a gated call needs redacting.
- **Option C, a resume state apart from the trace (3.0, only if measured):** B extended from waiting calls to the
  whole conversation and session data. The cleanest end state, but most of its value over B is in later turns' history
  and prompt caching, which should be measured first.

What is in place instead: option 0. The docs (`docs/agents/guardrails.mdx`) say not to combine a trace redactor with
gated tools whose arguments it would match, and #402's branch (`fix/redacted-paused-calls-as-made`) keeps its code and
test cases.

No decision is needed now. Before 3.0, the consolidation RFC decides whether a resume reads its state from a record
kept apart from the trace (C, generalised), which removes this bug with the rest of the trace-as-state problems. If a
deployment needs to redact gated arguments before then, the question here applies: **may it store gated calls'
arguments encrypted in its trace store?** Yes means B. No means A.

## The problem

A resumed turn runs its waiting tool calls with the arguments it reads back from the tracing provider. With a
`_trace_redactor`, those are the placeholders (`card="[REDACTED]"`), and two things go wrong on `main`:

- The approval id hashes the call's path, arguments and binding (`runnable._approval_id_for`), so it no longer matches
  the card the person answered. They are asked again.
- Once approved there, the tool runs with `card="[REDACTED]"`.

This affects every way of resuming: `parent_id` + `resume=`, HTTP `/run` and `/stream`, a durable `ChatSession`, a
`suspend()` question, a slash command, and a caller's own `messages=`.

## What other frameworks do

From their documentation:

- **LangGraph.** Interrupts resume from checkpoints, which hold the full state. To protect them,
  [`EncryptedSerializer`](https://reference.langchain.com/python/langgraph.checkpoint/serde/encrypted/EncryptedSerializer)
  encrypts checkpoints at rest (AES). On LangSmith deployments, setting `LANGGRAPH_AES_KEY` does it for every
  checkpoint, and a [custom encryption module](https://docs.langchain.com/langsmith/custom-encryption) supports
  per-tenant keys or a key service. Tracing is a separate system.
- **Temporal.** Workflow state is stored in full. A [payload codec](https://docs.temporal.io/payload-codec) encrypts
  every payload in the application's own process, so the server only holds ciphertext and the keys stay with the
  application. The web UI and CLI call a [codec server](https://docs.temporal.io/self-hosted-guide/data-encryption)
  that the application hosts, to show decrypted values to authorized viewers. Nothing is encrypted by default.
- **OpenAI Agents SDK.** A paused run is a `RunState` the application serializes itself and stores where it likes,
  then resumes once the interruptions are approved or rejected
  ([human-in-the-loop](https://openai.github.io/openai-agents-python/human_in_the_loop)).
- **Pydantic AI** ([deferred tools](https://ai.pydantic.dev/deferred-tools)) **and the Vercel AI SDK**
  ([tool approvals](https://ai-sdk.dev/docs/agents/tool-approvals)). A pause ends the run with the pending approvals,
  identified by tool call id. The application resumes by sending the message history back with the answers. It owns
  that history; the frameworks do not redact it.
- **Langfuse** ([masking](https://langfuse.com/docs/observability/features/masking)). Masking is a function the SDK
  runs over trace data before export. It changes only what Langfuse stores; the application keeps the raw data.

The pattern: the state a run resumes from keeps the real values, encrypted where that matters, and redaction applies
to observability only. Timbal uses one store for both. That is why a redactor breaks resumes here, and also why other
code has to cope with a store that hands back altered values (prompt sections' `_pin_as_written`, for example).

## What #402 does, and what it costs

#402 was closed without merging. This section describes its branch, which A and B below are measured against.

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

Document an exemption: a redactor never touches waiting calls' inputs. This is what is in place now that #402 is
closed: the docs say not to combine a trace redactor with gated tools whose arguments it would match.

Rejected as the long-term answer. The arguments of gated tools are often exactly the sensitive values (the card being
charged, the account being deleted). An exemption means storing them in clear.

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

## Option C: a resume state apart from the trace

B extended from the waiting calls' arguments to all the state a resume reads: the conversation memory and the session
data. Sealed at a turn's end and at a pause (not at every mid-run save), next to the redacted trace. A deployment with
no redactor needs none of it: its trace already is the state.

**What it buys over B.**

- Later turns read the real conversation. Today they load the redacted history: CLAUDE.md documents it as intended, so
  this is a behaviour change, and with C it becomes a policy the application chooses (real or redacted history).
- Warmer prompt caches in a redacting deployment (expected, not measured). Within a turn the model reads the live
  memory, with the real values. The next turn loads the redacted history, so its prompt differs from the cached one
  from the first redacted value on, and the cache is written again from there, once per redacted value.
- Code that copes with a redacted store being read back as state could go: `_pin_as_written` for prompt sections, and
  #402's `as_stored` sections.

**What it costs over B.**

- Every reader of memory or session data from the trace must prefer the sealed state: memory resolution
  (`resolve_memory`, `_previous_memory`), prepared compaction records (`__prepared_compaction` in session data),
  durable `ChatSession` recovery, and session keys such as `__loaded_tools` and `__prompt_sections`.
- A wider exposure: the key plus the store reveal every redacted value of the conversation, not only waiting calls'
  arguments.
- One more copy of the conversation per turn in storage (see "Costs, measured").

## Option D: keep secrets out of the model's calls

For the most sensitive values, the standard practice is tokenization. The model never sees the value: it passes a
reference (a payment-method id, a vault handle), and the tool resolves it when it runs. Then a gated call holds
nothing that needs redacting, and the problem this RFC is about does not arise for those tools.

- **Why it matters.** Storing card numbers, even encrypted, brings the store into PCI DSS scope. B and C store them
  encrypted; D stores none.
- **In Timbal.** A "secret reference" parameter type. The application registers the secret where it gets it (a form,
  a vault, a payment provider) and the model sees a handle. The handler receives the value. Neither memory nor traces
  hold it, and the approval card shows the handle or a masked display string.
- **Limits.** It is application design plus a framework helper, not a fix for arbitrary redactors. A redactor that
  masks an email address in `send_email(to=...)` still needs A or B.
- **Effort.** A framework helper and application changes. No claim machinery.

## Costs, measured

Measured on an Apple Silicon Mac with `cryptography`'s `AESGCM` (AES-256-GCM), over JSON shaped like conversation
memory. x86 servers with AES instructions are expected to be in the same range.

| Size | Encrypt | Decrypt | Base64 (to store it in JSON) | JSON round trip (already paid today) |
|---|---:|---:|---:|---:|
| 100 KB | 0.02 ms | 0.02 ms | 0.1 ms | 0.4 ms |
| 1 MB | 0.17 ms | 0.16 ms | 1.1 ms | 3.8 ms |
| 10 MB | 2.4 ms | 1.9 ms | 11 ms | 49 ms |

- **CPU.** Small next to what a save already costs: the JSON dump of the same data takes longer, and a save to the
  platform is about 85 ms of network.
- **Storage.** The sealed copy is a third larger than the plain data (base64). B seals only waiting calls' arguments,
  which is tiny. C adds one copy of the conversation per turn; the trace already holds about one copy per model call
  (82–92 % of a trace is model calls repeating their input, `rfcs/platform-trace-storage.md`).
- **Import.** `cryptography` takes 48 ms to import cold. Import it only when keys are configured.
- **Reads.** A resume already reads the root span and the pause record, so the sealed data comes back in the same
  request, plus milliseconds to decrypt.
- **Keys.** Load the key at startup (an environment variable or a mounted secret). Calling a cloud key service on every
  save would add a network round trip each time.

## Backend changes

For B or C, the sealed data can be an opaque field inside the trace the platform already stores (the pause record, the
root span). No new endpoint and no schema change. The platform needs:

1. a key per app, from its secrets store into the runtime, with rotation;
2. its UI and any indexing to ignore the field;
3. nothing that decrypts on the server: the platform never sees plaintext, as with Temporal.

Not checked here, since the platform's code is outside this repo: whether it parses or indexes root metadata, and any
field size limits. A value that `_shrink` cuts after a 413 only fails closed.

Optional and larger: a separate state store with its own retention and access control, or decrypted views in the UI
(Temporal's codec-server model). Neither is needed for correctness.

## Comparison

| | #402 (closed) | A: gate decides | B: sealed arguments | C: sealed resume state |
|---|---|---|---|---|
| Resume on another worker | Refused | Refused | Runs as made (with the key) | Same as B |
| Resume in the same process | Runs as made | Runs as made | Runs as made with the key; refused without | Same as B |
| Later turns' history | Redacted | Redacted | Redacted | Real or redacted, by policy |
| Claim mechanisms | Gate's plus up-front | Gate's (plus multi-card refusals) | Gate's (plus multi-card refusals, keyless only) | Same as B |
| Process memory | Yes | Yes | None | None |
| `release_approval` | Needed | Multi-card refusals only | Multi-card refusals only, unless question 4 drops it | Same as B |
| Values stored | Ids of changed calls | Same | Arguments, encrypted | Conversation and session data, encrypted |
| New configuration | None | None | Seal keys | Seal keys |
| Timbal effort | Done | Moderate | Larger | Largest |
| Main open question | None | `Cancel` semantics | Storing encrypted arguments | Worth it over B? |

D is not in the table: it is a pattern for the most sensitive tools, used alongside A or B.

| Goal | Option |
|---|---|
| Fix the bug with the least risk | B, or A if encrypted storage is not acceptable |
| Strictest privacy (nothing stored, in any form) | D for payment and secret tools, A for the rest |
| Cleanest architecture | C, if its gains over B are measured and wanted |

## Recommendation

1. #402 is closed. Keep its branch and its test cases (2,756 lines in `test_trace_redaction_resume.py`) for whichever
   option is built.
2. Until 3.0: option 0, documented in `docs/agents/guardrails.mdx`.
3. For 3.0: decide under workstream 4 of `rfcs/3.0-consolidation.md`. There, C is weighed for what it removes from
   every resume, not only for this bug, and adopted only if a prototype removes more code than it adds.
4. If a deployment needs redacted gated arguments before then, build B if it may store them encrypted, else A. Build
   B in this order:
   - option A's refusal check, without process memory, so keyless deployments refuse everywhere;
   - then sealing and opening;
   - then `release_approval` only if question 4 keeps it.
5. Consider D as a feature for payment and secret tools, whichever is built.
6. Whatever is built, agree the case list and the merge bar of the consolidation RFC before the first review round.

## Open questions

1. Is storing encrypted arguments acceptable, and who holds the key on the platform?
2. Without a key, should the process that paused a turn still give its calls back (#402's behaviour)? Keeping it
   keeps the process memory and the two-behaviour split. Dropping it is what makes B simple.
3. Under A or B: a `Cancel` stops at its event (as on `main`), or before anything of the batch runs (as in #402)?
4. A refused call that waited on several cards: claim them all or nothing (with `release_approval`), or claim one key
   for the call? One key per call only protects the call if every gate inside it also checks that key, so it is not
   free either. Under A and B alike, this is what decides whether `release_approval` stays.
5. Should exporters ever receive the sealed field, for example to replicate traces to a second store that resumes runs?
6. How much does redacted history cost in prompt caching on a redacting deployment? This decides most of C's value.
7. Should later turns see the real conversation (C), or is today's redacted history the behaviour we want?
8. Should Timbal offer secret references (D), and which tools ship with them first (payments, credentials)?
