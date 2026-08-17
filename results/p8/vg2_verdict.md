# vg2 re-validation verdict — budget closed for U, lane fix insufficient for FF

2026-08-17, complete (6/6 rows, 0 failures, spec
`p8ops/specs/vg2_revalidation.json`, spec_sha256
`cc88dd37c0361d792240d8ecb90d7cdfc26c68f5c84674201c3114340c32bc95`;
prereg: `task_designs.md` Amendment 2 remedies 1–2 and its pre-stated
reading order; code at `16498f8`). Ran overnight on Vast.ai (3× RTX 4090,
lane sm_89, wheel 2.13.0+cu126; instances 47899090 / 47900544 / 47901278,
all destroyed on drain; per-row measurement files under
`results/p8/fleet/vg2_*.jsonl`).

## Outcomes (all six rows censored)

| row | protocol | final gates | measurement file |
|---|---|---|---|
| vg2_u_gpt_s0 | 96k single cosine, `--lr-horizon 96000` | u_latest 0.357 / u_retain 0.307 / u_decor 0.301 | `vg2_u_gpt_s0.f23f52d808d6.620c28b7.jsonl` |
| vg2_u_gpt_s1 | 96k, same | 0.419 / 0.339 / 0.277 | `vg2_u_gpt_s1.e153e03dcd7e.89779ee2.jsonl` |
| vg2_u_bdh_pilot | 96k, same | 0.372 / 0.354 / 0.301 | `vg2_u_bdh_pilot.ac30ce38ba3f.6b3460ee.jsonl` |
| vg2_ff_gpt_s0 | 48k, amended aligned lane (c238b7a) | gate_ff 0.313 | `vg2_ff_gpt_s0.ac30ce38ba3f.fe8da19f.jsonl` |
| vg2_ff_gpt_s1 | 48k, same | gate_ff 0.309 (bit-exact `<unset>` floor, all 97 gate reads) | `vg2_ff_gpt_s1.f23f52d808d6.89c2864c.jsonl` |
| vg2_ff_bdh_pilot | 48k, same | gate_ff 0.313 | `vg2_ff_bdh_pilot.e153e03dcd7e.ec9aeb75.jsonl` |

Bar in force: U requires u_latest AND u_retain AND u_decor ≥ 0.9 on the
positive control; FF requires gate_ff ≥ 0.9 twice. Nothing here is within
2× of bar.

## U: the budget hypothesis is refuted (plateau, not deceleration)

Amendment 2's remedy 1 predicted U was budget-limited ("0→0.403 at 48k,
still climbing"). The 96k runs falsify the "still climbing" extrapolation —
the 48k value IS the asymptote. Per row, u_latest at the 48k mark vs the
back-half (48k–96k) mean of 97 gate reads:

| row | @48k | back-half mean | back-half range | final |
|---|---|---|---|---|
| vg2_u_gpt_s0 | 0.380 | 0.400 | 0.271–0.504 | 0.357 |
| vg2_u_gpt_s1 | 0.481 | 0.391 | 0.295–0.496 | 0.419 |
| vg2_u_bdh_pilot | 0.380 | 0.385 | 0.310–0.488 | 0.372 |

48,000 additional steps at useful LR (the cosine held LR ≥ 2e-4
throughout) moved no split's mean; the trajectories oscillate trendlessly
in a ±0.1 band. u_retain and u_decor show the same flat shape at ~0.25–0.28
mean. This is the pre-registered branch, verbatim from Amendment 2:

> if U censors again with a plateau below bar, the budget explanation is
> closed and the task-lever axes (episode length D3, batch size, probe
> economics R3) get their turn.

**Consequence: the budget explanation is CLOSED.** 96k does NOT become a
protocol default for anything (48k remains the §A3 default). The next U
iteration must move a task lever: episode length (D3), batch size, or
probe economics (R3).

(Noted for completeness: vg2_u_bdh_pilot's single loss=0.275 reading at
it=94500 is batch-composition noise — loss returned to 2.29/2.31/2.77 on
the next three reads and no gate moved.)

## FF: the lane fix was necessary but not sufficient

Amendment 2's remedy 2 (landed, c238b7a) put FF on the aligned lane,
raising effective supervised answers/step ffmix 10.6→15.2 — a measured
~43% density increase with the severing mismatch removed. Outcome: all
three rows still finish at the `<unset>` floor (0.309); across every gate
read of all three runs, gate_ff never exceeded 0.328 (floor + ~5 episodes).
The control converges to the constant answer and never leaves it — the
same signature as vg1, at higher density.

**Consequence: structural severing is closed as the SOLE FF mechanism.**
The lane fix stays (it removed a real train/eval distance mismatch), but
FF's next iteration needs a different lever. The pre-Amendment-2 verdict's
remedy list already named the untested half: **mixture share / LM
fraction** (raise FF episode share in ffmix; drop the LM fraction for
family-pure gate runs toward 0.10). That is the natural next candidate,
but it is NOT yet pre-registered — the FF remedy decision goes through a
task_designs amendment before any re-run.

## Verdict (H1-form, unchanged)

The positive control still clears no family bar, so the binding rule holds:
**no BDH conclusion of any kind is drawn from U/FF/PAR cells until a recipe
iteration passes the control.** The 8B unlock matrix's U/FF/PAR columns
remain blocked — including the starred B1a/B3 state-editability cells,
which are FF-criterion cells. BDH is not exonerated and not indicted by
these rows; the instrument is not yet calibrated to ask the question.

What this wave did buy, positively: the mechanism space is now genuinely
narrowed by measurement — for U, budget and density are both closed
(leaving task structure); for FF, severing and lane density are closed
(leaving mixture economics and task structure); PAR's shortcut diagnosis
stands from vg1 with its k-curriculum remedy still pending design. Three
families, three closed wrong explanations, zero spent 8B runs.

## Ops note

First full Vast.ai production wave: 6/6 rows clean on 3 instances (plus 2
boot lemons destroyed pre-launch — lemon rate comparable to RunPod's but
detected cheaply by the sshd-wait gate). Wave wall-clock 22:57–01:46 UTC;
cost ≈ $2.5 at ~$0.30/hr/instance. The 10-minute sshd wait (efbab7f) and
the registry/port-re-resolve discipline both earned their keep. Dedicated
anchor-bench record for Vast (referee residual F6) remains open — next
Vast wave should land it before training rows.
