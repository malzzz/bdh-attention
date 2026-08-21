# AGENTS.md — operating discipline for agents in this repo

Read with `CLAUDE.md`, which carries the hard repo rules (GPU lock, git lock,
frozen paths, checkpoint policy, harness gate). This file is about *how* to
work without wrecking your own context or trusting the wrong thing.

## Command-output discipline

Never stream high-volume or long-running command output into agent context.

- Redirect verbose stdout/stderr to a file.
- For long-running jobs, launch them detached and inspect them with bounded
  queries.
- Never use `tee` for verbose jobs unless its stdout is redirected away from
  the agent.
- When checking progress, use `tail -n 50`, `grep`, `rg`, `jq`, or another
  bounded summary.
- On command failure, inspect the final 100–200 lines first; expand only when
  necessary.
- For logs expected to exceed ~200 lines, write to the scratchpad or the
  project's log directory instead of emitting them.
- Prefer machine-readable summaries/status files over continuous console
  output.
- Do not repeatedly read an entire log file. Search for specific events and
  read narrow ranges.

## Background jobs

- **Do not double-background.** A `nohup … &` *inside* an already-backgrounded
  call dies with its parent shell and leaves you a zero-byte output file and a
  success exit code. Run the job as the foreground command of the backgrounded
  call.
- A single `argv` entry is capped at 128 KB (`MAX_ARG_STRLEN`) regardless of
  `ARG_MAX`. Large inputs go in a file or a request body, never an argument.
- Prefer a job that writes a status file you can poll over one you must watch.

## Trusting tools and their output

Today's failures were all of one shape: **the tool reported something other
than what happened.**

- **Not-rejected is not supported.** A flag that doesn't error may still be
  ignored. `model_reasoning_effort=ultra` never errored and is not a real
  tier. Verify a setting by its *effect* (token counts, timings, artifacts),
  never by absence of an error and never by the model's self-report.
- **Error messages can point at a plausible wrong fix.** A permission denial
  surfaced as `"timeout waiting for response"`, whose obvious remedy —
  shrink the input — would have produced a clean run on truncated data with
  nothing indicating the premise had collapsed. Confirm the cause before
  acting on the remedy.
- **Validate a check by making it fail.** A rule that passes may be passing
  vacuously. Run it against a state where it *should* fire before trusting a
  green result. `q0x_lint`'s L6 rewrite failed exactly this control on its
  first version and was rewritten.
- **Verify citations mechanically.** Any file:line + quote produced by a model
  gets checked against the real file by script, not read charitably.

## Lemmas and composition

**When a lemma simplifies an individual component, prove that the
simplification commutes with the aggregation the estimand actually uses.**
This is not "scalar summaries are bad" — it is narrower and better supported.
Twice in one day a property established for individual objects was silently
assumed to survive composition:

- **PAR** — per-class shortcut ceilings were each proved, then treated as
  bounding their union and product. `bound(A) ∧ bound(B)` says nothing about
  `A×B`; PAR-S fell to exactly that product.
- **The v-independence lemma** — `‖M_t‖/‖M_0‖` is `v`-free for a *single*
  write, so `q0x_capture.py` deliberately dropped `v`. For a *sum* of writes
  `⟨u_i v_iᵀ, u_j v_jᵀ⟩_F = ⟨u_i,u_j⟩⟨v_i,v_j⟩`, so every cross term needs
  `v` and the lemma does not survive summation.

Before relying on a per-component simplification, write down the aggregation
(sum, union, product, max) and check it explicitly. The failure is silent in
both directions: the PAR one produced a false ceiling, the `v` one produced a
capture that cannot answer the question it was later asked.

## Checks must be able to fail

**A check that always alarms is not conservative; it is non-informative** —
and worse than absent, because it looks like coverage. A check that can never
alarm is the same defect wearing the opposite sign.

`provenance()` carried `git_dirty = bool(git status --porcelain)`. This repo
requires untracked `*.pt` checkpoints in the working tree, so that expression
is permanently non-empty: the flag reported "this artifact came from
uncommitted code" for every artifact ever produced, including ones whose every
tracked file matched HEAD. It was introduced to establish reproducibility and
established nothing.

**So: for every gate that matters, demonstrate it in both states before
trusting it.** Not "the assertion exists" — evidence that it has been observed
to pass AND to fail under controlled conditions. `q0x_lint` L6 was rewritten
only after a positive control against a pre-fix tree made it fire; its first
version passed vacuously and looked identical to a working rule.

Related: keep provenance properties separate rather than merging them into one
convenient boolean. **tracked_dirty** is implementation reproducibility;
**untracked** is environmental contamination possibility. They answer different
questions and a single flag can only lie about one of them.

And sample provenance **before** the process can create or rotate its own
files, or the writer observes its own output as workspace contamination — a
tree that is clean until measured.

## Claims and documents

- Withdrawing a claim in one document does not retract it in the others.
  Record it in `results/p9/orphan_catalog.md` — quoting the *live* text, which
  registers the needle that `q0x_lint` L6 then enforces permanently.
- Pre-registrations are append-only. Never edit one in place, even to fix a
  stale number; append an amendment and retain the original verbatim.
