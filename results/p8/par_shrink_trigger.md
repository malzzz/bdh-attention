# R3 criterion-side trigger — measured across every PAR row on disk

CPU only, no GPU, no new runs. Recomputed from the committed per-row
JSONL gate reads. R3 (task_designs.md:2978) conditions its
shrink-the-task branch on: *on some row of the wave, `m78` >= 0.9 at
two consecutive gates while `m1516` <= 0.6*.

`m34` = min(gate_par_k3, gate_par_k4); `m78`, `m1516` likewise.

| row | arm | gates | M34 | M78 | M1516 | R3 criterion-side |
|---|---|---:|---:|---:|---:|---|
| `par_curr_bdh_pilot` | BDH | 82 | 1.0000 | 1.0000 | 0.9688 | **YES** — it=9000/9500, m78=0.977/0.977, m1516=0.000/0.000 |
| `par_curr_bdh_s1` | BDH | 63 | 1.0000 | 1.0000 | 1.0000 | **YES** — it=17000/17500, m78=1.000/0.996, m1516=0.000/0.000 |
| `par_curr_bdh_s2` | BDH | 97 | 1.0000 | 0.9922 | 0.7578 | **YES** — it=24000/24500, m78=0.965/0.969, m1516=0.055/0.000 |
| `par_curr_bdh_s3` | BDH | 90 | 1.0000 | 1.0000 | 1.0000 | **YES** — it=9000/9500, m78=0.910/0.969, m1516=0.000/0.000 |
| `par_curr_s0` | control | 97 | 0.1250 | 0.0820 | 0.0977 | no |
| `par_curr_s1` | control | 97 | 0.0352 | 0.0312 | 0.0273 | no |
| `par_curr_s2` | control | 97 | 0.4961 | 0.5273 | 0.3984 | no |
| `par_curr_s3` | control | 97 | 0.0000 | 0.0000 | 0.0000 | no |
| `par_curr_s4` | control | 97 | 0.4219 | 0.4375 | 0.4688 | no |
| `par_curr_s5` | control | 97 | 0.4531 | 0.4766 | 0.4258 | no |
| `par_warm2_s0` | control | 97 | 0.4023 | 0.2773 | 0.2695 | no |
| `par_warm2_s1` | control | 97 | 0.0469 | 0.0781 | 0.0586 | no |

## Result

- **Control rows: 0/8 meet the condition.** Max `M78` over all control rows: **0.5273**, against a 0.9 threshold.
- **BDH rows: 4/4 meet it.** Max `M78`: 1.0000.

The condition is met **only on BDH rows**. `gate_par_run` was **LOW**
(G = 0.5273 on every RP row, vg4 §2), not the HIGH that R3's own text
also requires.

The controls' max `M78` of 0.5273 sits essentially **at** the audited
{7,8} shortcut ceiling of 0.5117 (`par_shrink_shortcuts.py`): on the
pair that would become the top load under the shrink, the controls are
scoring what a closed-form shortcut reader scores, at `k_hi` = 16.

That is *evidence for* the miscalibration hypothesis rather than against
it — a model in the constant/shortcut basin at every `k` is exactly what
"the task range is outside its resolution" predicts — but it is **not**
the count-resolution signature R3's condition describes (resolves to 8,
fails at 16). The two clauses point at different worlds; the
disambiguation, and the ruling taken for this wave, are in
`results/p8/prereg/par_shrink.md` §1.

