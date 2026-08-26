"""B1a flip-flop expressibility certificate (P8_DESIGN §0 bracket, §4 B1a).

Claim certified: with the K1 delta rule exactly as pre-registered in
P8_DESIGN §1 — S ← (I − s_t k̂_t k̂_tᵀ)S + k_t v_tᵀ, NORMALIZED erase
direction, RAW write k, s_t = σ(w·x_t) — hand-set weights implement a
multi-register flip-flop: SET writes a register's value, RESET drives
s_t → 1 on the register's own address and erases it (magnitude-exact,
independent of accumulated mass), the probe answers the current value or
<unset>. The B0 ablation (identical weights, s ≡ 0) fails the same
episodes by mass war — the contrast that attributes the capability to the
erase operator alone.

Construction (gated MirrorBDH, nh=1, raw norm, RoPE on, L=1 primary):
  - registers K1..K4 on slow-pair addresses (E responds to Kᵢ only, so the
    RESET token's code IS the register address: k̂ = e_addr(i) and the
    erase is exact with zero collateral on other registers);
  - SET(Kᵢ,Vⱼ) = Kᵢ+Vⱼ+cmd token; RST(Kᵢ) = Kᵢ+RST+zr+cmd (zr is the
    <unset> evidence the RESET's own write deposits); PROBE = Kᵢ+Q;
  - say rules: open on Q, test Vⱼ (or zr) − μ·common, conclude ansⱼ/ansU;
    answer = argmax over {ansV1..V4, ansU} at the probe position;
  - gate wire w = (c1·RST − c2·common)/d: realized s_t = 1.0000 at RESET
    tokens and ≤ 1e-10 elsewhere (σ saturation; logged per battery), the
    same on both levels in the L=2 rider (T21: s_t is per-level under the
    shared w).
  - rider variant "cmd": w driven by the cmd component instead —
    erase-before-write on EVERY command — which additionally handles
    superseded SETs (value rebind without RESET). Reported as a rider;
    the primary bar is the spec form (erase on RESET only).

Frozen constants: gK=1.0 mu=0.05 oq=0.2 c1=240 c2=60, d=64, n=8192,
BETA=0.55. Bars: exhibit episode all-correct with per-probe margin > 0.2
(B1a, both L=1 and L=2, and the cmd rider); randomized battery (100
episodes, 3–4 registers, 5–9 commands, interleaved, random probe order)
B1a accuracy = 1.00; s≡0 ablation accuracy reported (expected << 1, with
the leak_stale signature on final-RESET registers).

Contrast with the B0 anti-write certificate (cert_b0_antiwrite.py): the
constructed B0 anti-write is budget-bounded (LN'd retrieval saturates;
fails at old-mass ≥ 3), while the delta erase is a projection — exact at
any accumulated mass. The battery's final-RESET-after-mass registers are
exactly where that difference lives.

Usage: PYTHONPATH=/data/alchemical-rabbit/bdh-attention python p7/certs/cert_b1a_ff.py
Output: results/p8/certs/cert_b1a_ff.json
"""

import json
import random
import sys

import torch

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
sys.path.insert(0, "/data/alchemical-rabbit/bdh-investigation/constructions")  # READ-ONLY

from common import Vocab, WeightBuilder, proj      # noqa: E402
from p7.certs.mirror_ext import MirrorBDH          # noqa: E402

OUT = "/data/alchemical-rabbit/bdh-attention/results/p8/certs/cert_b1a_ff.json"

d, n = 64, 8192
REGS = ["K1", "K2", "K3", "K4"]
VALS = ["V1", "V2", "V3", "V4"]
V = Vocab(REGS + VALS + ["RST", "zr", "cmd", "Q", "common", "pad"]
          + ["ans" + x for x in VALS] + ["ansU"], d)
BETA = 0.55
P = dict(gK=1.0, mu=0.05, oq=0.2, c1=240.0, c2=60.0)
MARGIN_BAR = 0.2
ANS = ["ans" + x for x in VALS] + ["ansU"]


def tok(*parts):
    v = torch.zeros(d, dtype=torch.float64)
    for p in parts:
        v = v + V.e[p]
    v = v / max(1, len(parts)) ** 0.5
    return (1 - BETA ** 2) ** 0.5 * v + BETA * V.e["common"]


def SET(i, j):
    return (REGS[i], VALS[j], "cmd")


def RST(i):
    return (REGS[i], "RST", "zr", "cmd")


def PRB(i):
    return (REGS[i], "Q")


def build():
    W = WeightBuilder(d, n)
    for i, K in enumerate(REGS):
        adim, _ = W.pair_dims(W.slow_pair(i))
        W.set_addr(adim, V.e[K], gain=P["gK"])
    for k, X in enumerate(VALS):
        sdim, _ = W.pair_dims(W.slow_pair(6 + k))
        W.set_rule(sdim, open_on=V.e["Q"],
                   test=V.e[X] - P["mu"] * V.e["common"],
                   conclude=V.e["ans" + X], open_gain=P["oq"])
    udim, _ = W.pair_dims(W.slow_pair(12))
    W.set_rule(udim, open_on=V.e["Q"],
               test=V.e["zr"] - P["mu"] * V.e["common"],
               conclude=V.e["ansU"], open_gain=P["oq"])
    return W


def wire(variant):
    drive = V.e["RST"] if variant == "rst" else V.e["cmd"]
    return ((P["c1"] * drive - P["c2"] * V.e["common"]) / d).unsqueeze(0)


def run(stream, variant="rst", s_zero=False, n_layer=1):
    W = build()
    delta = ({"s_override": 0.0} if s_zero
             else {"w": wire(variant), "mode": "b1a"})
    m = MirrorBDH(W.E.unsqueeze(0), W.Ev.unsqueeze(0), W.D,
                  n_layer=n_layer, norm="raw", rope=True, delta=delta)
    h = torch.stack([tok(*s) if isinstance(s, tuple) else tok(s)
                     for s in stream])
    return m.forward(h, trace=True)


def answers(out, stream):
    got = {}
    for t, s in enumerate(stream):
        if isinstance(s, tuple) and "Q" in s:
            p = {a: proj(out[t], V.e[a]).item() for a in ANS}
            srt = sorted(p.values(), reverse=True)
            got[s[0]] = (max(p, key=p.get), srt[0] - srt[1])
    return got


# Exhibit: K1 SET,RST,SET(new) -> V2 (re-set after reset);
#          K2 SET x3 then RST -> unset (erase beats mass — the money cell,
#          placed beyond the B0 anti-write certificate's old-mass bound);
#          K3 SET early, never reset -> V4 (survives others' resets).
EX = ["pad", SET(2, 3), SET(0, 0), SET(1, 2), "pad", RST(0), SET(1, 2),
      "pad", SET(0, 1), SET(1, 2), RST(1), "pad", PRB(0), PRB(1), PRB(2)]
TRUTH = {"K1": "ansV2", "K2": "ansU", "K3": "ansV4"}


def gen_episode(rng, variant):
    R = rng.choice([3, 4])
    n_cmd = rng.randint(5, 9)
    state, touched, cmds = {}, set(), []
    for _ in range(n_cmd):
        i = rng.randrange(R)
        cur = state.get(i, "untouched")
        if cur == "untouched":
            state[i] = rng.randrange(4)
            cmds.append(SET(i, state[i]))
        elif cur is None:
            if rng.random() < 0.2:
                cmds.append(RST(i))              # reset-on-unset (legal)
            else:
                state[i] = rng.randrange(4)
                cmds.append(SET(i, state[i]))
        else:
            r = rng.random()
            if variant == "cmd" and r < 0.3:
                state[i] = rng.randrange(4)      # supersede without reset
                cmds.append(SET(i, state[i]))
            elif r < 0.55:
                cmds.append(SET(i, state[i]))    # repeat value (mass)
            else:
                cmds.append(RST(i))
                state[i] = None
        touched.add(i)
    stream = ["pad"]
    for c in cmds:
        stream.append(c)
        if rng.random() < 0.4:
            stream.append("pad")
    order = sorted(touched)
    rng.shuffle(order)
    truth = {REGS[i]: ("ansU" if state[i] is None
                       else "ans" + VALS[state[i]]) for i in order}
    return stream + [PRB(i) for i in order], truth


def battery(variant, s_zero, n_ep=100, seed=0):
    rng = random.Random(seed)
    per, per_set, per_rst = [0, 0], [0, 0], [0, 0]
    ep_ok = 0
    s_cmd_min, s_other_max = 1.0, 0.0
    for _ in range(n_ep):
        stream, truth = gen_episode(rng, variant)
        out, tr = run(stream, variant=variant, s_zero=s_zero)
        got = answers(out, stream)
        all_ok = True
        for reg, want in truth.items():
            ok = got[reg][0] == want
            per[1] += 1
            per[0] += ok
            tgt = per_rst if want == "ansU" else per_set
            tgt[1] += 1
            tgt[0] += ok
            all_ok &= ok
        ep_ok += all_ok
        if not s_zero:
            s = tr[0]["s"][0]
            drive = "RST" if variant == "rst" else "cmd"
            for t, st in enumerate(stream):
                if isinstance(st, tuple) and drive in st:
                    s_cmd_min = min(s_cmd_min, s[t].item())
                else:
                    s_other_max = max(s_other_max, s[t].item())
    return {"episodes": n_ep, "episode_all_correct": ep_ok / n_ep,
            "register_acc": per[0] / per[1],
            "final_SET_acc": per_set[0] / max(1, per_set[1]),
            "final_RESET_acc": per_rst[0] / max(1, per_rst[1]),
            "n_registers": per[1],
            "s_drive_min": s_cmd_min if not s_zero else None,
            "s_other_max": s_other_max if not s_zero else None}


def main():
    res = {"constants": dict(P), "margin_bar": MARGIN_BAR, "d": d, "n": n,
           "beta": BETA}
    ok = True

    ex = {}
    for lbl, kw in [("b1a_rst_L1", dict(variant="rst")),
                    ("b1a_rst_L2", dict(variant="rst", n_layer=2)),
                    ("b1a_cmd_L1", dict(variant="cmd")),
                    ("ablation_s0_L1", dict(s_zero=True))]:
        out, tr = run(EX, **kw)
        got = answers(out, EX)
        correct = all(got[r][0] == TRUTH[r] for r in TRUTH)
        min_m = min(m for _, m in got.values())
        ex[lbl] = {"answers": {r: {"got": g, "margin": m}
                               for r, (g, m) in got.items()},
                   "all_correct": correct, "min_margin": min_m}
        if lbl.startswith("b1a"):
            ok = ok and correct and min_m > MARGIN_BAR
        else:
            ok = ok and not correct              # ablation MUST fail
        print(f"  exhibit {lbl:15s}: "
              + " ".join(f"{r}:{g[3:]}({m:+.2f})"
                         for r, (g, m) in got.items())
              + f"  all_correct={correct}")
    res["exhibit"] = ex

    # instrument row: erase mass + key norms on the exhibit (O7 probe)
    out, tr = run(EX, variant="rst")
    em = tr[0]["erase_mass"][0]
    kn = tr[0]["k_norm"][0]
    rst_t = [t for t, s in enumerate(EX)
             if isinstance(s, tuple) and "RST" in s]
    oth_t = [t for t in range(len(EX)) if t not in rst_t]
    res["instruments"] = {
        "erase_mass_at_RST": [em[t].item() for t in rst_t],
        "erase_mass_max_elsewhere": max(em[t].item() for t in oth_t),
        "k_norm_min_nonpad": min(kn[t].item() for t in range(len(EX))
                                 if kn[t] > 0),
        "k_norm_max": kn.max().item(),
        "s_at_RST_L1": [tr[0]["s"][0, t].item() for t in rst_t]}

    print("  battery (100 eps each):")
    bat = {}
    for lbl, variant, s0 in [("b1a_rst", "rst", False),
                             ("ablation_rst_grammar", "rst", True),
                             ("b1a_cmd", "cmd", False),
                             ("ablation_cmd_grammar", "cmd", True)]:
        b = battery(variant, s0)
        bat[lbl] = b
        print(f"    {lbl:22s} ep_ok {b['episode_all_correct']:.2f}  "
              f"reg_acc {b['register_acc']:.3f}  set/rst "
              f"{b['final_SET_acc']:.3f}/{b['final_RESET_acc']:.3f}"
              + (f"  s_drive_min {b['s_drive_min']:.6f} s_other_max "
                 f"{b['s_other_max']:.2e}" if not s0 else ""))
    res["battery"] = bat
    ok = ok and bat["b1a_rst"]["episode_all_correct"] == 1.0 \
        and bat["b1a_cmd"]["episode_all_correct"] == 1.0 \
        and bat["ablation_rst_grammar"]["episode_all_correct"] < 1.0

    res["verdict"] = "PASS" if ok else "FAIL"
    print(f"B1A FLIP-FLOP CERTIFICATE: {res['verdict']}")
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[saved {OUT}]")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
