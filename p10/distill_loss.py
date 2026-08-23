"""P10 — candidate-set KL loss for the train.py distillation hook.

KL(teacher || student) over the closed candidate set at the sampled
probe positions (Amendment 3 dosage: draw_idx mod 16 == 0). Teacher
targets are precomputed log-probs (p10.wave_precompute); the student
side is gathered from the training forward's logits — no extra model
calls. Positions: mask=1 positions whose provenance draw carries a
target (O2-severed positions are already mask=0, so they never enter).
"""

from __future__ import annotations


def distill_kl(logits, mb, prov, targets, cand_ids, teacher_lp, device):
    """Returns (kl_mean_over_positions, n_positions) or (None, 0)."""
    B = logits.shape[0]
    total = None
    n = 0
    if prov["lane"] == "packed":
        for b in range(B):
            wd, _wo = prov["windows"][b]
            sup = mb[b].nonzero().flatten().tolist()
            for j in sup:
                gidx = wd[j + 1]
                if gidx not in targets:
                    continue
                sl = logits[b, j].float()
                cids = cand_ids[gidx].to(device)
                slc = sl[cids]
                slc = slc - slc.logsumexp(0)
                tlp = teacher_lp[gidx].to(device)
                tlp = tlp - tlp.logsumexp(0)     # teacher LOG-probs:
                tp = tlp.exp()                   # KL >= 0 (the offset
                kl = (tp * (tlp - slc)).sum()    # logsumexp(tlp) is a
                total = kl if total is None else total + kl  # per-target
                n += 1                                           # constant)
    else:
        for b, recd in enumerate(prov["rows"]):
            gidx = recd.get("_gidx")
            if gidx not in targets:
                continue
            sup = mb[b].nonzero().flatten().tolist()
            if not sup:
                continue
            cids = cand_ids[gidx].to(device)
            tlp = teacher_lp[gidx].to(device)
            tlp = tlp - tlp.logsumexp(0)
            tp = tlp.exp()
            for j in sup:
                sl = logits[b, j].float()
                slc = sl[cids]
                slc = slc - slc.logsumexp(0)
                kl = (tp * (tlp - slc)).sum()
                total = kl if total is None else total + kl
                n += 1
    if total is None:
        return None, 0
    return total / n, n
