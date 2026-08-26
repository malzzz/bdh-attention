# P10 grok-hunt record

## Purpose

Find a fresh f3 BDH run that reaches held-out `gate_k4 >= 0.9`, with dense
checkpoints around the transition for the state-geometry analysis proposed in
`P10_NOTEBOOK.md` Entry 022.

## Protocol

- Model: 6,584,832-parameter denominator-normalized RoPE BDH, six shared levels.
- Data: episode recipe `f3`.
- Fresh data seeds: 20000, 20001, 20002; initialization seed 0.
- Cap: 60,000 updates; LR horizon: 100,000.
- Gate: 256 held-out examples every 500 updates, BF16.
- Transition criterion: two consecutive `gate_k4 >= 0.9`, then 2,000-update consolidation.
- Dense checkpoint request: updates 20,000–60,000 every 1,000.
- Runtime: local RTX 4090, PyTorch 2.13.0+cu126.
- Training-code revision recorded by each run: `651900b`.

## Result

All three runs were right-censored at 60,000 updates. None found the requested
full-binding transition.

| data seed | run UUID | final gate_k1 | final gate_k4 | maximum gate_k4 | first update at maximum | final loss |
|---:|---|---:|---:|---:|---:|---:|
| 20000 | `36251d88` | 0.781250 | 0.234375 | 0.292969 | 53,000 | 0.320032 |
| 20001 | `09ed2203` | 0.984375 | 0.273438 | 0.320312 | 42,500 | 0.326223 |
| 20002 | `0e54f1b9` | 0.984375 | 0.222656 | 0.308594 | 40,500 | 0.291494 |

This is a negative search result, not evidence that a transition cannot occur
later. It does show that three additional fresh 60k runs did not reproduce a
clean `gate_k4 >= 0.9` event. The dense transition analysis remains censored.

## Artifacts

- `grokhunt_*.jsonl`: structured training and gate trajectories.
- `train_*.log`: console records, including terminal censor status.
- `hunt_stdout.log`: serial launch/completion record.
- `p10/grok_hunt.sh`: launch script.
- `p10/grok_transition_analysis.py`: transition-analysis utility.

Checkpoints remain disk-only under the repository checkpoint policy and are
not part of the Git record.
