"""E1b — forced-choice likelihood readout of the E1 episodes.

Instrument = closed-set continuation log-prob ranking, per
results/p9/prereg_e1b_forced_choice.md (committed alone, 8cabd9d).
Removes production entirely: one teacher-forced forward per episode over
prefix + each candidate; no generation. Resolves E1's memory-vs-production
ambiguity (raw ≫ chat, par=0.000) at the family level.

Episodes are byte-identical to E1 (imported frozen builders, same seeds).
Eval-only, no training. Weights are read from disk by the HF loader
(disk-loaded, meta-safe) — never off an offloaded module.

Usage:
  python -m p9.e1b_forced_choice \
      --model-path /data/hf-cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
      --families u,ff,par,rec --n 64 --out results/p9/e1b_fc.json

(point at the snapshots/<rev> dir, not the cache repo root — the root has
no tokenizer files and the HF loader fails on it)

CUDA work must run under the repo GPU lock:
  flock -w 7200 /data/alchemical-rabbit/bdh-attention/.gpu.lock -c '<cmd>'
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from p9.e1_pretrained import (build_episodes, input_device, load_model,
                              render, wilson_ci)


# ------------------------------------------------------------- candidates

def candidates_for(ep: dict, family: str) -> list[str] | None:
    """Closed candidate set per the preregistration, from episode
    structure. Returns None for FF <unset> trials (no answer to rank)."""
    ans = ep["answer"]
    if family == "par":
        cands = ["even", "odd"]
    elif family == "ff":
        if ans == "<unset>":
            return None
        cands = sorted({v for (_k, v) in ep["set_pairs"]})
    elif family == "u":
        cands = sorted({v for (_k, v) in ep["events"]})
    elif family == "rec":
        cands = sorted(set(ep["vals"]))
    else:
        raise ValueError(f"unknown family {family!r}")
    assert ans in cands, f"answer {ans!r} not in its own candidate set"
    return cands


# ------------------------------------------------------------- scoring

@torch.no_grad()
def score_episode_fc(model, tok, ep: dict, family: str,
                     pad_id: int):
    """Return (cands, lps) or 'anomaly' or None (FF unset trial).

    Continuation = ' ' + candidate (the episode stream is space-joined,
    so the answer follows the probe after one space — identical treatment
    for every candidate). lp(c) = sum log-prob of c's continuation tokens
    in ONE batched teacher-forced forward. Prefix-alignment is verified
    per candidate; any failure marks the episode a boundary anomaly.
    """
    cands = candidates_for(ep, family)
    if cands is None:
        return None
    prefix_text = render(ep)
    prefix_ids = tok(prefix_text, add_special_tokens=False).input_ids
    full_seqs, cont_lens = [], []
    for c in cands:
        full_ids = tok(prefix_text + " " + c,
                       add_special_tokens=False).input_ids
        if full_ids[:len(prefix_ids)] != prefix_ids:
            return "anomaly"
        cont = full_ids[len(prefix_ids):]
        if not cont:
            return "anomaly"
        full_seqs.append(full_ids)
        cont_lens.append(len(cont))

    L = max(len(s) for s in full_seqs)
    ids = torch.full((len(full_seqs), L), pad_id, dtype=torch.long)
    attn = torch.zeros((len(full_seqs), L), dtype=torch.long)
    for i, s in enumerate(full_seqs):
        ids[i, :len(s)] = torch.tensor(s)
        attn[i, :len(s)] = 1
    dev = input_device(model)
    out = model(input_ids=ids.to(dev), attention_mask=attn.to(dev))
    logits = out.logits
    lps = []
    for i, s in enumerate(full_seqs):
        # slice the continuation rows BEFORE float() so the full-vocab
        # log_softmax never materializes over padded positions
        cl = cont_lens[i]
        seg = logits[i, len(s) - cl - 1:len(s) - 1].float()
        tgt = torch.tensor(s[len(s) - cl:], device=dev)
        lps.append(torch.log_softmax(seg, -1)
                   .gather(1, tgt.unsqueeze(1)).sum().item())
    return cands, lps


def run_fc_family(model, tok, family: str, n: int, pad_id: int):
    eps = build_episodes(family, n)
    rows, anomalies, unset = [], 0, 0
    scored = correct = ties = 0
    chance_sum = 0.0
    margins = []
    for idx, ep in enumerate(eps):
        res = score_episode_fc(model, tok, ep, family, pad_id)
        if res is None:                      # FF <unset> trial
            unset += 1
            rows.append({"kind": "unset"})
            continue
        if res == "anomaly":
            anomalies += 1
            rows.append({"kind": "anomaly"})
            continue
        cands, lps = res
        ai = cands.index(ep["answer"])
        best_other = max(lps[j] for j in range(len(cands)) if j != ai)
        ok = lps[ai] > best_other
        tie = lps[ai] == best_other
        scored += 1
        correct += int(ok)
        ties += int(tie)
        chance_sum += 1.0 / len(cands)
        margins.append(lps[ai] - best_other)
        row = {"kind": "value", "correct": ok, "n_cands": len(cands),
               "margin": round(lps[ai] - best_other, 4)}
        if family == "u":
            row["probe_kind"] = ep["probe_kind"]
        if family == "par":
            row["k"] = ep["k"]
        rows.append(row)

    out = {
        "fc": correct / scored if scored else None,
        "fc_ci": list(wilson_ci(correct, scored)),
        "n_scored": scored,
        "chance": chance_sum / scored if scored else None,
        "mean_margin": sum(margins) / len(margins) if margins else None,
        "ties": ties,
        "boundary_anomalies": anomalies,
        "unset_excluded": unset,
        "n_cands_min": min((r["n_cands"] for r in rows
                            if r["kind"] == "value"), default=None),
        "n_cands_max": max((r["n_cands"] for r in rows
                            if r["kind"] == "value"), default=None),
        "rows": rows,
    }
    if family == "u":
        for pk in ("latest", "retain"):
            sub = [r for r in rows
                   if r["kind"] == "value" and r["probe_kind"] == pk]
            c = sum(int(r["correct"]) for r in sub)
            out[f"fc_{pk}"] = c / len(sub) if sub else None
            out[f"fc_{pk}_ci"] = list(wilson_ci(c, len(sub)))
            out[f"n_{pk}"] = len(sub)
    if family == "par":
        for k in (2, 4, 8, 16):
            sub = [r for r in rows
                   if r["kind"] == "value" and r["k"] == k]
            c = sum(int(r["correct"]) for r in sub)
            out[f"fc_k{k}"] = c / len(sub) if sub else None
            out[f"fc_k{k}_ci"] = list(wilson_ci(c, len(sub)))
            out[f"n_k{k}"] = len(sub)
    return out


# ------------------------------------------------------------- checks

def instrument_checks(tok, families: list[str], n: int) -> dict:
    """Prereg obligations 1+3, before any family number is read."""
    strings = {"even", "odd"}
    sizes: dict[str, list[int]] = {}
    for fam in families:
        sizes[fam] = []
        for ep in build_episodes(fam, n):
            cands = candidates_for(ep, fam)
            if cands is None:
                continue
            sizes[fam].append(len(cands))
            strings.update(cands)
    roundtrip = {s: (tok.decode(tok.encode(s, add_special_tokens=False))
                     .strip().replace(" ", "") == s)
                 for s in sorted(strings)}
    return {
        "candidate_roundtrip_all_ok": all(roundtrip.values()),
        "candidate_roundtrip_failures":
            [s for s, ok in roundtrip.items() if not ok],
        "n_candidate_strings": len(strings),
        "candidate_set_sizes": {
            f: {"min": min(v), "max": max(v),
                "mean": round(sum(v) / len(v), 3), "n_episodes": len(v)}
            for f, v in sizes.items() if v},
    }


# ------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--families", default="u,ff,par,rec")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--out", default="results/p9/e1b_fc.json")
    args = ap.parse_args()

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]
    families = [f.strip() for f in args.families.split(",") if f.strip()]

    t0 = time.time()
    model, tok = load_model(args.model_path, args.device_map, dtype)
    pad_id = (tok.pad_token_id if tok.pad_token_id is not None
              else tok.eos_token_id)

    checks = instrument_checks(tok, families, args.n)
    results = {
        "instrument": "forced-choice continuation log-prob (E1b)",
        "prereg": "results/p9/prereg_e1b_forced_choice.md (8cabd9d)",
        "model_path": args.model_path,
        "tokenizer_id": getattr(tok, "name_or_path", None),
        "device_map": args.device_map, "dtype": args.dtype,
        "n": args.n, "load_seconds": round(time.time() - t0, 1),
        "scoring": {
            "continuation": "render(ep) + ' ' + candidate",
            "boundary_rule": "ids(prefix+c) must begin with ids(prefix); "
                             "else episode excluded as boundary anomaly",
            "correct": "lp(answer) strictly greater than every competitor",
            "condition": "raw only (chat excluded per prereg)",
        },
        "checks": checks,
        "families": {},
    }
    print(f"[e1b] checks: roundtrip_ok="
          f"{checks['candidate_roundtrip_all_ok']} "
          f"sizes={checks['candidate_set_sizes']}", flush=True)

    for fam in families:
        res = run_fc_family(model, tok, fam, args.n, pad_id)
        results["families"][fam] = res
        print(f"[e1b] {fam}: fc={res['fc']} ci={res['fc_ci']} "
              f"n={res['n_scored']} chance={res['chance']:.4f} "
              f"margin={res['mean_margin']:.3f} ties={res['ties']} "
              f"anomalies={res['boundary_anomalies']} "
              f"unset={res['unset_excluded']}", flush=True)

    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"[e1b] written {args.out}")


if __name__ == "__main__":
    main()
