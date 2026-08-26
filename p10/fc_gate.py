"""Phase 10 — byte-level forced-choice gate for bdh / gptrope checkpoints.

Ports the E1b scoring formula (results/p9/prereg_e1b_forced_choice.md)
to the V3.1 byte vocabulary. In V3.1 every answer (nonce, "even"/"odd")
is a SINGLE vocab token, so the continuation is exactly one token and
the FC score is the gathered log-prob at the answer position — the exact
byte-level analog of E1b's continuation log-prob ranking, with no
tokenizer boundary to misalign.

Episodes are byte-identical to E1/E1b (imported frozen builders via
p9.e1_pretrained.build_episodes). Candidate sets follow
p9.e1b_forced_choice.candidates_for (episode-internal competitors, FF
<unset> trials excluded from the primary metric).

Forward path mirrors GateRunner exactly: right-pad fixed tensors
(_pad_tensors, "right-padding exact under strict causality"), bf16
autocast unless --fp32, eval mode, no_grad.

Usage:
  PYTHONPATH=/data/alchemical-rabbit/bdh-attention \
  /data/alchemical-rabbit/bdh-poc/.venv/bin/python -m p10.fc_gate \
      --ckpt results/p9/full_par_basin_bdh8_s2.pt \
      --families u,ff,par,rec --n 64 --out results/p10/fc_smoke.json

CUDA work under the repo GPU lock:
  flock -w 7200 /data/alchemical-rabbit/bdh-attention/.gpu.lock -c '<cmd>'
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from p7.gates import _pad_tensors, PAD_T                    # noqa: E402
from p7.modeling import BDH, BDHConfig                       # noqa: E402
from p9.e1_pretrained import build_episodes                  # noqa: E402
from p9.e1b_forced_choice import candidates_for, wilson_ci   # noqa: E402
from p7.data_tasks import V31                                # noqa: E402
from p10.pool import build_par_battery, battery_balance_check  # noqa: E402


def load_checkpoint(path: str, device: str):
    """Returns (model, is_bdh, cfg_dict). Rebuilds the config recorded
    in the checkpoint; never guesses architecture fields."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg_d = dict(ck["cfg"])
    if "norm" in cfg_d:                       # BDHConfig has norm; gpt does not
        cfg_d.pop("grad_ckpt", None)          # train-time only
        model = BDH(BDHConfig(**cfg_d)).to(device)
        is_bdh = True
    else:
        sys.path.insert(0, os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "review"))
        from gpt_rope import RoPEGPT, RoPEGPTConfig
        model = RoPEGPT(RoPEGPTConfig(**cfg_d)).to(device)
        is_bdh = False
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if unexpected:
        raise ValueError(f"unexpected keys in checkpoint: {unexpected[:5]}")
    if missing:
        # non-persistent buffers (erase_smax_real, gate_rebase_real, freqs)
        ok = {k.split(".")[0] for k in missing}
        if not ok <= {"erase_smax_real", "gate_rebase_real", "freqs"}:
            raise ValueError(f"missing keys in checkpoint: {missing[:5]}")
    model.eval()
    return model, is_bdh, cfg_d


@torch.no_grad()
def run_fc_family(model, is_bdh, family: str, n: int, batch: int,
                  device: str, fp32: bool, par_pool: str = "e1"):
    """One batched pass over all candidate rows of the family's pool.

    par_pool selects the PAR episode source: "e1" = the frozen E1/E1b
    pool (k ∈ {2,4,8,16}, all even); "battery" = the P10 mixed-parity
    battery (k ∈ {3,4,7,8,15,16}, n per cell, parity-balanced).
    """
    if family == "par" and par_pool == "battery":
        eps = build_par_battery(n)
    else:
        eps = build_episodes(family, n)
    rows, row_last, row_cand, row_ep, row_str, unset = [], [], [], [], [], 0
    for idx, ep in enumerate(eps):
        cands = candidates_for(ep, family)
        if cands is None:                       # FF <unset> trial
            unset += 1
            continue
        prefix = V31.enc(ep["ctx"] + ep["probe"])
        for c in cands:
            rows.append(prefix + [V31.stoi[c]])
            row_last.append(len(prefix) - 1)    # logits predicting the cand
            row_cand.append(V31.stoi[c])
            row_str.append(c)
            row_ep.append(idx)

    x, last, cand = _pad_tensors(rows, row_cand, device)
    last = torch.tensor(row_last, device=device)
    fn = (lambda xb: model(xb, need_state=False)[0]) if is_bdh \
        else (lambda xb: model(xb)[0])

    scores = []
    for i in range(0, x.size(0), batch):
        xb, lb, cb = x[i:i + batch], last[i:i + batch], cand[i:i + batch]
        if device.startswith("cuda") and not fp32:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = fn(xb)
        else:
            lg = fn(xb)
        lp = torch.log_softmax(
            lg[torch.arange(xb.size(0), device=device), lb].float(), -1)
        scores.append(lp[torch.arange(xb.size(0), device=device), cb])
    scores = torch.cat(scores).cpu().tolist()

    per_ep: dict[int, dict] = {}
    for r, idx in enumerate(row_ep):
        d = per_ep.setdefault(idx, {"ans": eps[idx]["answer"], "lp": {}})
        d["lp"][row_str[r]] = scores[r]

    scored = correct = ties = 0
    chance_sum = 0.0
    margins = []
    per_episode = {}
    for idx in sorted(per_ep):
        d = per_ep[idx]
        ans, lp = d["ans"], d["lp"]
        best_other = max(v for c, v in lp.items() if c != ans)
        ok = lp[ans] > best_other
        scored += 1
        correct += int(ok)
        ties += int(lp[ans] == best_other)
        chance_sum += 1.0 / len(lp)
        margins.append(lp[ans] - best_other)
        row = {"kind": "value", "correct": ok, "n_cands": len(lp),
               "margin": round(lp[ans] - best_other, 4)}
        ep = eps[idx]
        if family == "u":
            row["probe_kind"] = ep["probe_kind"]
        if family == "par":
            row["k"] = ep["k"]
        per_episode[idx] = row

    out = {
        "fc": correct / scored if scored else None,
        "fc_ci": list(wilson_ci(correct, scored)),
        "n_scored": scored,
        "chance": chance_sum / scored if scored else None,
        "mean_margin": sum(margins) / len(margins) if margins else None,
        "ties": ties,
        "unset_excluded": unset,
        "n_episodes": len(eps),
        "rows": [per_episode.get(i, {"kind": "unset"}) for i in range(len(eps))],
    }
    if family == "u":
        for pk in ("latest", "retain"):
            sub = [r for r in per_episode.values()
                   if r["kind"] == "value" and r.get("probe_kind") == pk]
            c = sum(int(r["correct"]) for r in sub)
            out[f"fc_{pk}"] = c / len(sub) if sub else None
            out[f"fc_{pk}_ci"] = list(wilson_ci(c, len(sub)))
            out[f"n_{pk}"] = len(sub)
    if family == "par":
        for k in sorted({r.get("k") for r in per_episode.values()
                         if r["kind"] == "value"}):
            sub = [r for r in per_episode.values()
                   if r["kind"] == "value" and r.get("k") == k]
            c = sum(int(r["correct"]) for r in sub)
            out[f"fc_k{k}"] = c / len(sub) if sub else None
            out[f"fc_k{k}_ci"] = list(wilson_ci(c, len(sub)))
            out[f"n_k{k}"] = len(sub)
    return out


def instrument_checks(families: list[str], n: int) -> dict:
    """Prereg obligation analog for the byte vocab: every candidate
    string must be a single V3.1 token that round-trips."""
    strings = set()
    for fam in families:
        for ep in build_episodes(fam, n):
            cands = candidates_for(ep, fam)
            if cands is not None:
                strings.update(cands)
    fails = []
    for s in sorted(strings):
        if s not in V31.stoi or V31.itos[V31.stoi[s]] != s:
            fails.append(s)
    return {"candidate_roundtrip_all_ok": not fails,
            "candidate_roundtrip_failures": fails,
            "n_candidate_strings": len(strings)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--families", default="u,ff,par,rec")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--par-pool", default="e1", choices=["e1", "battery"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    checks = instrument_checks(families, args.n)
    if "par" in families and args.par_pool == "battery":
        checks["par_battery_balance"] = battery_balance_check(
            build_par_battery(args.n))
    model, is_bdh, cfg_d = load_checkpoint(args.ckpt, args.device)

    results = {
        "instrument": "byte-level forced-choice (P10 port of E1b)",
        "ckpt": args.ckpt, "ckpt_cfg": cfg_d, "is_bdh": is_bdh,
        "device": args.device, "fp32": args.fp32, "n": args.n,
        "par_pool": args.par_pool,
        "scoring": {
            "candidates": "episode-internal, per E1b prereg",
            "correct": "lp(answer) strictly greater than every competitor",
            "continuation": "single V3.1 token per candidate",
            "forward": "GateRunner fast-lane: right-pad fixed tensors, "
                       "bf16 autocast unless --fp32",
        },
        "checks": checks,
        "families": {},
    }
    print(f"[p10fc] checks: roundtrip_ok={checks['candidate_roundtrip_all_ok']}"
          f" ({checks['n_candidate_strings']} strings)", flush=True)

    for fam in families:
        res = run_fc_family(model, is_bdh, fam, args.n, args.batch,
                            args.device, args.fp32, args.par_pool)
        results["families"][fam] = res
        print(f"[p10fc] {fam}: fc={res['fc']} ci={res['fc_ci']} "
              f"n={res['n_scored']} chance={res['chance']:.4f} "
              f"margin={res['mean_margin']:.3f} ties={res['ties']} "
              f"unset={res['unset_excluded']}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"[p10fc] written {args.out}")


if __name__ == "__main__":
    main()
