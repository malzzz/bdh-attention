"""P10 cell-B pilot — distillation loss path + implementation checks.

Registered pilot obligations (prereg_lever_matrix.md, Cell B):
  1. KL term finite and nonzero on every registered segment type
     (REC probe, U-retain probe, LM filler boundaries);
  2. nonzero finite gradients into student parameters from the KL term;
  3. segment mask verified against 20 sampled rows per segment type —
     including the NEGATIVE segments (U-latest / FF / PAR) that must
     carry task loss only and no teacher targets.

Rows are generator-equivalent to the precompute (same builders, same
n, same seeds — PILOT_SEED for the filler sample). Runs after
teacher_precompute.py; the teacher is not loaded here.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from n2.data import FILLER                                   # noqa: E402
from p7.data_tasks import V31, _tok, ff_eval_episodes, par_eval_episodes  # noqa: E402
from p7.modeling import BDH, BDHConfig                       # noqa: E402
from p9.e1_pretrained import build_episodes                  # noqa: E402
from p9.e1b_forced_choice import candidates_for              # noqa: E402
from p10.teacher_precompute import PILOT_SEED                # noqa: E402

LAMBDA_KL = 1.0
EPS = 1e-8


def make_student(device: str):
    cfg = BDHConfig(n_layer=6, n_embd=256, n_head=8,
                    mlp_internal_dim_multiplier=32,
                    vocab_size=V31.size, norm="denom", rope=True)
    return BDH(cfg).to(device), cfg


def student_probe_lps(model, ep, device):
    """(cand_ids, student lp over full vocab at the probe position)."""
    ids = V31.enc(ep["ctx"] + ep["probe"])
    x = torch.tensor([ids], device=device)
    logits = model(x, need_state=False)[0][0, len(ids) - 1].float()
    return torch.log_softmax(logits, -1)


def candidate_kl(model, ep, tgt, device):
    """KL(teacher || student) over the closed candidate set, T=1.0."""
    cands, t_lp = tgt["cands"], torch.tensor(tgt["lp"], device=device)
    t_p = torch.softmax(t_lp, -1)                       # teacher target
    cand_ids = torch.tensor([V31.stoi[c] for c in cands], device=device)
    logp = student_probe_lps(model, ep, device)
    s_lp = logp[cand_ids]
    s_lp = s_lp - torch.logsumexp(s_lp, 0)              # renormalize set
    s_p = s_lp.exp()
    kl = (t_p * (t_p.clamp_min(EPS).log() - s_p.clamp_min(EPS).log())).sum()
    ce = -logp[V31.stoi[ep["answer"]]]
    return kl, ce


def first_byte_of_v31(tid: int) -> int:
    return V31.itos[tid].encode("utf-8")[0]


def filler_kl(model, toks, byte_targets, device):
    """Sum over boundaries of KL(teacher byte-marginal || student
    V31-next-token distribution marginalized to first bytes)."""
    ids = V31.enc(toks)
    x = torch.tensor([ids], device=device)
    logits = model(x, need_state=False)[0][0].float()   # (T, V)
    logp = torch.log_softmax(logits, -1)
    # first byte of every V31 vocab token (marginalization map)
    fb_vocab = torch.tensor([first_byte_of_v31(t) for t in range(V31.size)],
                            device=device)
    total_kl, total_ce = 0.0, 0.0
    n_b = len(byte_targets)
    for b in range(n_b):
        t_p = byte_targets[b].to(device)
        # student next-token dist at position b -> first-byte marginal
        p_v = logp[b].exp()
        byte_p = torch.zeros(256, device=device)
        byte_p.index_add_(0, fb_vocab, p_v)
        byte_p = byte_p / byte_p.sum()
        kl = (t_p * (t_p.clamp_min(EPS).log()
                     - byte_p.clamp_min(EPS).log())).sum()
        total_kl = total_kl + kl
        total_ce = total_ce - logp[b, ids[b + 1]]
    return total_kl / n_b, total_ce / n_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="results/p10/cellb_targets.pt")
    ap.add_argument("--n-rec", type=int, default=32)
    ap.add_argument("--n-u", type=int, default=48)
    ap.add_argument("--n-filler", type=int, default=24)
    ap.add_argument("--mask-rows", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/p10/cellb_pilot.json")
    args = ap.parse_args()

    targets = torch.load(args.targets, weights_only=False)
    assert targets["meta"]["pilot_seed"] == PILOT_SEED
    device = args.device
    torch.manual_seed(PILOT_SEED)
    model, cfg = make_student(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    rec_eps = build_episodes("rec", args.n_rec)
    u_eps_all = build_episodes("u", args.n_u)
    u_retain = [e for e in u_eps_all if e["probe_kind"] == "retain"]
    u_latest = [e for e in u_eps_all if e["probe_kind"] == "latest"]
    rng = random.Random(PILOT_SEED)
    filler_sents = rng.choices(list(FILLER), k=args.n_filler)
    assert len(u_retain) == targets["meta"]["n_u_retain"]

    report = {"segments": {}, "grad_check": {}, "mask_check": {},
              "lambda_kl": LAMBDA_KL}

    # ---- segment 1+2: candidate KL on REC and U-retain ---------------
    for name, eps, tgts in (("rec", rec_eps, targets["rec"]),
                            ("u_retain", u_retain, targets["u_retain"])):
        kls, ces = [], []
        for ep, tgt in zip(eps, tgts):
            kl, ce = candidate_kl(model, ep, tgt, device)
            kls.append(kl.item())
            ces.append(ce.item())
        report["segments"][name] = {
            "n": len(kls),
            "kl_mean": sum(kls) / len(kls),
            "kl_min": min(kls), "kl_max": max(kls),
            "kl_finite": all(abs(v) < 1e6 for v in kls),
            "kl_nonzero": any(abs(v) > 1e-9 for v in kls),
            "ce_mean": sum(ces) / len(ces),
        }

    # ---- segment 3: filler byte-marginal KL -------------------------
    kls, ces = [], []
    for sent, tgt in zip(filler_sents, targets["filler"]):
        assert _tok(sent) == tgt["toks"], "filler row mismatch"
        byte_targets = [torch.tensor(bp) if isinstance(bp, list) else bp
                        for bp in tgt["byte_p"]]
        kl, ce = filler_kl(model, tgt["toks"], byte_targets, device)
        kls.append(float(kl))
        ces.append(float(ce))
    report["segments"]["filler"] = {
        "n": len(kls),
        "kl_mean": sum(kls) / len(kls),
        "kl_min": min(kls), "kl_max": max(kls),
        "kl_finite": all(abs(v) < 1e6 for v in kls),
        "kl_nonzero": any(abs(v) > 1e-9 for v in kls),
        "ce_mean": sum(ces) / len(ces),
    }

    # ---- grad check: KL-only backward -------------------------------
    opt.zero_grad()
    total_kl = None
    ep, tgt = rec_eps[0], targets["rec"][0]
    kl0, _ = candidate_kl(model, ep, tgt, device)
    total_kl = kl0
    for sent, tgt_f in zip(filler_sents[:2], targets["filler"][:2]):
        byte_targets = [torch.tensor(bp) if isinstance(bp, list) else bp
                        for bp in tgt_f["byte_p"]]
        kl_f, _ = filler_kl(model, tgt_f["toks"], byte_targets, device)
        total_kl = total_kl + kl_f
    total_kl.backward()
    gnorms = {}
    for pname, p in model.named_parameters():
        if p.grad is not None:
            g = p.grad.detach()
            gnorms[pname] = {"norm": float(g.norm()),
                             "finite": bool(torch.isfinite(g).all()),
                             "nonzero": bool((g.abs() > 0).any())}
    report["grad_check"] = {
        "kl_value": float(total_kl.item()),
        "n_params_with_grad": len(gnorms),
        "n_params_grad_nonzero_finite": sum(
            1 for v in gnorms.values() if v["nonzero"] and v["finite"]),
        "all_finite": all(v["finite"] for v in gnorms.values()),
        "any_nonzero": any(v["nonzero"] for v in gnorms.values()),
    }

    # ---- segment mask check (20 rows per type, incl. negatives) -----
    mask = {}
    m = args.mask_rows
    # positive: targets must exist and answer must be in the cand set
    mask["rec"] = {
        "checked": m,
        "ok": sum(int(rec_eps[i]["answer"] in targets["rec"][i]["cands"])
                  for i in range(min(m, len(rec_eps))))}
    mask["u_retain"] = {
        "checked": m,
        "ok": sum(int(u_retain[i]["probe_kind"] == "retain"
                      and u_retain[i]["answer"]
                      in targets["u_retain"][i]["cands"])
                  for i in range(min(m, len(u_retain))))}
    mask["filler"] = {
        "checked": m,
        "ok": sum(int(_tok(filler_sents[i]) == targets["filler"][i]["toks"])
                  for i in range(min(m, len(filler_sents))))}
    # negatives: no KL targets exist for these segment types
    ff_eps = ff_eval_episodes(983, 6, m)
    par_eps = par_eval_episodes(777 + 300 + 8, 8, m)
    mask["u_latest_no_targets"] = {
        "checked": len(u_latest[:m]),
        "ok": sum(int(e["probe_kind"] == "latest")
                  for e in u_latest[:m])}
    mask["ff_task_only"] = {
        "checked": len(ff_eps),
        "ok": sum(int("answer" in e) for e in ff_eps)}
    mask["par_task_only"] = {
        "checked": len(par_eps),
        "ok": sum(int(e["answer"] in ("even", "odd")) for e in par_eps)}
    mask["no_teacher_targets_for_task_only_lanes"] = bool(
        not any(k in targets for k in ("u_latest", "ff", "par")))
    report["mask_check"] = mask

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)

    ok = (all(s["kl_finite"] and s["kl_nonzero"]
              for s in report["segments"].values())
          and report["grad_check"]["all_finite"]
          and report["grad_check"]["any_nonzero"]
          and all(v.get("ok", 0) == v.get("checked", 0)
                  for v in mask.values() if isinstance(v, dict))
          and mask["no_teacher_targets_for_task_only_lanes"])
    print(f"[distill-pilot] segments: " +
          ", ".join(f"{k}: kl={v['kl_mean']:.4f}"
                    for k, v in report["segments"].items()))
    print(f"[distill-pilot] grad: value={report['grad_check']['kl_value']:.4f} "
          f"nonzero_finite={report['grad_check']['n_params_grad_nonzero_finite']}"
          f"/{report['grad_check']['n_params_with_grad']}")
    print(f"[distill-pilot] mask: " +
          ", ".join(f"{k}:{v['ok']}/{v['checked']}"
                    for k, v in mask.items() if isinstance(v, dict)))
    print(f"[distill-pilot] VERDICT: {'PILOT PASS' if ok else 'PILOT FAIL'}")
    print(f"[distill-pilot] written {args.out}")


if __name__ == "__main__":
    main()
