# Task-validity gate verdict — U/FF/PAR uncalibrated under the frozen mixtures

2026-08-16, complete (9/9 runs, 48k single cosine, specs
`p8ops/specs/validity_gates.json`, prereg `task_designs.md` + Amendment 1).

## Outcomes (all censored at 48k)

| run | final gates |
|---|---|
| vg_u_gpt_s0 | u_latest 0.457 / u_retain 0.268 / u_decor 0.313 |
| vg_u_gpt_s1 | u_latest 0.403 / u_retain 0.244 / u_decor 0.229 |
| vg_u_bdh_pilot | u_latest 0.349 / u_retain 0.299 / u_decor 0.253 |
| vg_ff_gpt_s0 | gate_ff 0.309 (= the <unset> constant floor, bit-exact) |
| vg_ff_gpt_s1 | gate_ff 0.309 (same) |
| vg_ff_bdh_pilot | gate_ff 0.305 (same, within one episode) |
| vg_par_gpt_s0 | gate_par 0.0 (constant-parity cell signature) |
| vg_par_gpt_s1 | gate_par 0.0 (even-k cells 1.0, odd-k 0.0) |
| vg_par_bdh_pilot | gate_par 0.0 — **but k7=0.977/k8=0.59: partial small-k counting before defaulting to "even"** (noted for the real PAR battery) |

## Verdict (H1-form, per P8_DESIGN §2.1 and task_designs.md §8)

All three families are **uncalibrated as mixed**: the positive control does
not clear any family's bar, so **no BDH conclusion of any kind is drawn from
U/FF/PAR cells until a recipe iteration passes the control**. The 8B unlock
matrix's U/FF/PAR columns are blocked on this, exactly as designed.

## Reading, per the pre-stated order

Amendment 1 pre-stated supervision dilution as the first alternative to rule
out, and the evidence pattern matches it: (a) ~97% of gradient is LM
next-token in every mixture (measured before launch); (b) FF converges to
the constant answer instantly and never leaves it — the family signal is too
sparse to compete; (c) U's aligned rows supervise ONE token each (umix ≈16
answer tokens/step vs P7-REC-packed ≈410/step — a ~25× density deficit);
(d) the loss curves keep falling on the LM component throughout. A
task-unlearnability reading is NOT licensed yet — density must be fixed
first, and the F1→F2→F3 history is the precedent for recipes needing
iterations.

## Remedy iteration (recipe amendment, task semantics unchanged)

1. **U: pack episodes** (REC-style) instead of aligned rows — restores
   ~25× answer density; the O2 severing mask keeps packing exact; the
   single-probe/decorrelation/held-out designs are untouched.
2. **FF: pack likewise** (already packed — its deficit is the mixture
   share; raise FF episode share in ffmix and/or drop the LM fraction for
   family-pure gate runs to 0.10, keeping ≥ some LM to preserve the
   language-prior context).
3. **PAR: same LM-fraction reduction**; additionally note the BDH pilot's
   small-k counting signal suggests the task is learnable with density.
4. Re-run all 9 validity rows under the amended recipe (next fleet wave —
   Vast's first, key live). Bars unchanged; the gate rule unchanged.

Numbers committed under `fleet/vg_*`; this file is the phase record.

## Same-day context

8Z replication (in flight): 8zf_gpt_s2 val_bpb 0.6111 / icl −0.0965 —
within 0.3% of the s0 pilot (0.6129/−0.0963); the control replicates
tightly. BDH seeds s1/s2 + gpt_s1 finish tonight. m128_i2 acquired (0.965,
criterion 44k) — the n≫d behavioral clause closed positive same-day.
