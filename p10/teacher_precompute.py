"""P10 cell-B pilot — offline teacher targets for the registered segments.

Amendment 1 operationalization (results/p10/prereg_lever_matrix.md):
  - REC rows + U-retain probe positions: teacher candidate log-probs via
    the E1b scoring mechanism (p9.e1b_forced_choice.score_episode_fc,
    reused verbatim).
  - LM filler rows: teacher next-byte marginal at each V31 token
    boundary — prefix = rendered tokens so far + separator space, one
    teacher forward per boundary, BPE mass summed per leading byte.
  - U-latest / FF / PAR: no teacher targets by construction.

Pilot rows are generator-equivalent (same frozen builders/pools the mix
stream presents), sampled under a fixed pilot seed. Wave-integration
(stream-aligned precompute) is the post-pilot obligation.

Run under .gpu.lock; the teacher and the student never share the GPU in
the same phase (precompute first, distill after).
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from n2.data import FILLER                                   # noqa: E402
from p7.data_tasks import V31, _tok                          # noqa: E402
from p9.e1_pretrained import build_episodes                  # noqa: E402
from p9.e1b_forced_choice import candidates_for, score_episode_fc  # noqa: E402

PILOT_SEED = 20000
TEACHER_PATH_DEFAULT = "/data/alchemical-rabbit/qwen38-qua-moe/models/Qwen3.8-27B"


def load_teacher(path: str, max_gpu: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map="auto",
        max_memory={0: max_gpu, "cpu": "200GiB"})
    model.eval()
    return model, tok


@torch.no_grad()
def filler_byte_marginals(model, tok, text_prefix: str, topk: int = 1024):
    """Teacher next-byte marginal after `text_prefix`: one forward,
    teacher mass summed per leading byte over the top-k support and
    renormalized (ASCII filler)."""
    ids = tok(text_prefix, return_tensors="pt",
              add_special_tokens=False).input_ids.to(model.device)
    out = model(input_ids=ids)
    logits = out.logits[0, -1].float()
    vals, idx = torch.topk(logits, topk)
    probs = torch.softmax(vals, -1)
    byte_p = torch.zeros(256)
    for p, tid in zip(probs.tolist(), idx.tolist()):
        s = tok.decode([tid])
        if not s:
            continue
        byte_p[s.encode("utf-8")[0]] += p
    byte_p = byte_p / byte_p.sum()          # renormalize truncated mass
    return byte_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-path", default=TEACHER_PATH_DEFAULT)
    ap.add_argument("--max-gpu", default="16GiB")
    ap.add_argument("--n-rec", type=int, default=32)
    ap.add_argument("--n-u", type=int, default=48)
    ap.add_argument("--n-filler", type=int, default=24)
    ap.add_argument("--out", default="results/p10/cellb_targets.pt")
    args = ap.parse_args()

    rng = random.Random(PILOT_SEED)
    rec_eps = build_episodes("rec", args.n_rec)
    u_eps = [e for e in build_episodes("u", args.n_u)
             if e["probe_kind"] == "retain"]
    # FILLER pool has 13 sentences; the stream draws with replacement
    filler_sents = rng.choices(list(FILLER), k=args.n_filler)
    print(f"[precompute] rows: rec={len(rec_eps)} u_retain={len(u_eps)} "
          f"filler={len(filler_sents)}", flush=True)

    model, tok = load_teacher(args.teacher_path, args.max_gpu)
    pad_id = (tok.pad_token_id if tok.pad_token_id is not None
              else tok.eos_token_id)

    targets = {"meta": {"pilot_seed": PILOT_SEED,
                        "n_rec": len(rec_eps), "n_u_retain": len(u_eps),
                        "n_filler": len(filler_sents)},
               "rec": [], "u_retain": [], "filler": []}

    for i, ep in enumerate(rec_eps):
        res = score_episode_fc(model, tok, ep, "rec", pad_id)
        assert res not in (None, "anomaly"), f"rec row {i} failed scoring"
        cands, lps = res
        assert ep["answer"] in cands
        targets["rec"].append({"cands": cands, "lp": lps})
        if (i + 1) % 8 == 0:
            print(f"[precompute] rec {i + 1}/{len(rec_eps)}", flush=True)

    for i, ep in enumerate(u_eps):
        res = score_episode_fc(model, tok, ep, "u", pad_id)
        assert res not in (None, "anomaly"), f"u row {i} failed scoring"
        cands, lps = res
        assert ep["answer"] in cands
        targets["u_retain"].append({"cands": cands, "lp": lps,
                                    "probe_kind": ep["probe_kind"]})
        if (i + 1) % 8 == 0:
            print(f"[precompute] u_retain {i + 1}/{len(u_eps)}", flush=True)

    for i, sent in enumerate(filler_sents):
        toks = _tok(sent)
        boundaries = []
        for b in range(len(toks) - 1):
            prefix = " ".join(toks[:b + 1]) + " "
            byte_p = filler_byte_marginals(model, tok, prefix)
            assert abs(byte_p.sum().item() - 1.0) < 1e-3, \
                f"filler {i} boundary {b}: marginal does not sum to 1"
            boundaries.append(byte_p)
        targets["filler"].append({"toks": toks,
                                  "byte_p": [b for b in boundaries]})
        if (i + 1) % 6 == 0:
            print(f"[precompute] filler {i + 1}/{len(filler_sents)}",
                  flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(targets, args.out)
    print(f"[precompute] written {args.out}")


if __name__ == "__main__":
    main()
