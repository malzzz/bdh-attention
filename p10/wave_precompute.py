"""P10 wave precompute — stream-aligned teacher targets at the
registered dosage (Amendment 3: probes 1/16 draw-index-congruent,
filler excluded).

Replays the seeded mix stream EXACTLY the way train.py consumes it
(ProvMixedStreamer, stream seed = seed_data + 1, same per-step REC
curriculum), and scores the sampled REC probes and U-retain probes with
the teacher using the E1b mechanism (batched continuation log-probs,
prefix-alignment verified per row).

Output: one target store per seed — {draw_idx: {kind, cands, lp}} —
consumed by the distillation trainer keyed on the draw index of ITS
identical replay.

Run (cloud A100, teacher fully on GPU):
  python -m p10.wave_precompute --seed-data 20000 --out targets/20000.pt
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from p10.prov_stream import ProvMixedStreamer                # noqa: E402
from p9.e1b_forced_choice import candidates_for              # noqa: E402

B, T = 16, 512
DOSE_MOD_DEFAULT = 16


def stage(it: int):
    if it < 2000:
        return (0, False)
    if it < 10000:
        return (round(8 * (it - 2000) / 8000), False)
    return (8, True)


def load_teacher(path: str, max_gpu: str = "75GiB"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map="auto",
        max_memory={0: max_gpu, "cpu": "200GiB"})
    model.eval()
    return model, tok


def render(ep: dict) -> str:
    return " ".join(ep["ctx"] + ep["probe"])


@torch.no_grad()
def score_episodes_batched(model, tok, items: list[dict], device):
    """E1b mechanism, batched across episodes. items: dicts with
    'ep' and 'family'. Returns list of (cands, lps) aligned to items;
    an episode whose prefix-alignment fails returns ('anomaly', None)
    and must be dropped from the target store (logged)."""
    rows, row_span, row_item = [], [], []
    prefix_lens = []
    for i, it in enumerate(items):
        prefix_text = render(it["ep"])
        prefix_ids = tok(prefix_text, add_special_tokens=False).input_ids
        cands = candidates_for(it["ep"], it["family"])
        it["_cands"] = cands
        it["_prefix_len"] = len(prefix_ids)
        ok = True
        for c in cands:
            full = tok(prefix_text + " " + c,
                       add_special_tokens=False).input_ids
            if full[:len(prefix_ids)] != prefix_ids:
                ok = False
                break
            cont = full[len(prefix_ids):]
            if not cont:
                ok = False
                break
            rows.append(full)
            row_span.append((len(prefix_ids), len(full)))
            row_item.append(i)
        if not ok:
            it["_anomaly"] = True
    if not rows:
        return [(("anomaly" if it.get("_anomaly") else "empty"), None)
                for it in items]
    L = max(len(r) for r in rows)
    ids = torch.zeros((len(rows), L), dtype=torch.long)
    attn = torch.zeros((len(rows), L), dtype=torch.long)
    for r, seq in enumerate(rows):
        ids[r, :len(seq)] = torch.tensor(seq)
        attn[r, :len(seq)] = 1
    out = model(input_ids=ids.to(device), attention_mask=attn.to(device))
    logits = out.logits
    lps_by_item: dict[int, dict[str, float]] = {
        i: {} for i in range(len(items))}
    cand_idx: dict[int, int] = {}
    for r, i in enumerate(row_item):
        it = items[i]
        plen = it["_prefix_len"]
        s, e = row_span[r]
        seg = logits[r, s - 1:e - 1].float()
        tgt = ids[r, s:e].detach().clone().to(device)
        lp = torch.log_softmax(seg, -1) \
            .gather(1, tgt.unsqueeze(1)).sum().item()
        k = cand_idx.get(i, 0)
        lps_by_item[i][it["_cands"][k]] = lp
        cand_idx[i] = k + 1
    out_list = []
    for i, it in enumerate(items):
        if it.get("_anomaly"):
            out_list.append(("anomaly", None))
        else:
            lps = [lps_by_item[i][c] for c in it["_cands"]]
            out_list.append((it["_cands"], lps))
    return out_list


def collect_sampled_episodes(horizon: int, stream_seed: int, dose_mod: int):
    """CPU replay: collect the sampled probe episodes with draw indices.
    Episodes are dropped from the draw records as soon as their
    positions are consumed (packed lane) or drained (aligned lane), so
    memory stays bounded by the sampled subset."""
    stream = ProvMixedStreamer(stream_seed, mixture="mix")
    items = []
    stats = {"steps": 0, "draws": 0, "rec_scored": 0, "u_retain_scored": 0,
             "rec_total": 0, "u_total": 0, "aligned_batches": 0,
             "packed_batches": 0}
    tagged = 0
    added = set()                       # draws already captured (a packed
    # draw's tail overlaps into the next window; capture it once)
    for it in range(horizon):
        stream.set_stage(*stage(it))
        _out, prov = stream.batch(B, T, "cpu")
        stats["steps"] += 1
        stats["packed_batches" if prov["lane"] == "packed"
              else "aligned_batches"] += 1
        while tagged < len(stream.draws):
            rec = stream.draws[tagged]
            rec["_gidx"] = tagged
            stats["draws"] += 1
            if rec["kind"] == "rec":
                stats["rec_total"] += 1
            elif rec["kind"] == "u":
                stats["u_total"] += 1
            tagged += 1
        if prov["lane"] == "packed":
            seen = set()
            for wd, _wo in prov["windows"]:
                seen.update(wd)
            for gidx in seen:
                rec = stream.draws[gidx]
                if (gidx % dose_mod == 0 and rec["kind"] == "rec"
                        and gidx not in added):
                    stats["rec_scored"] += 1
                    items.append({"ep": rec["ep"], "family": "rec",
                                  "draw_idx": gidx})
                    added.add(gidx)
                if rec["kind"] in ("rec", "lm"):
                    rec.pop("ep", None)
                    rec.pop("sents", None)
        else:
            for rec in prov["rows"]:
                gidx = rec["_gidx"]
                if gidx % dose_mod == 0 and gidx not in added:
                    if rec["kind"] == "u" and \
                            rec["ep"]["probe_kind"] == "retain":
                        stats["u_retain_scored"] += 1
                        items.append({"ep": rec["ep"], "family": "u",
                                      "draw_idx": gidx})
                        added.add(gidx)
                rec.pop("ep", None)
                rec.pop("sents", None)
    return items, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-data", type=int, required=True)
    ap.add_argument("--horizon", type=int, default=50000)
    ap.add_argument("--dose-mod", type=int, default=DOSE_MOD_DEFAULT)
    ap.add_argument("--teacher-path",
                    default="/workspace/e1b/hf/hub/models--Qwen--Qwen3.8-27B"
                            "/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--max-gpu", default="75GiB")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stream_seed = args.seed_data + 1          # train.py convention
    print(f"[wave-precompute] replaying seed_data={args.seed_data} "
          f"(stream seed {stream_seed}) horizon={args.horizon} "
          f"dose 1/{args.dose_mod}", flush=True)
    items, stats = collect_sampled_episodes(args.horizon, stream_seed,
                                            args.dose_mod)
    print(f"[wave-precompute] collected {len(items)} sampled episodes "
          f"(rec {stats['rec_scored']}, u_retain "
          f"{stats['u_retain_scored']})", flush=True)

    model, tok = load_teacher(args.teacher_path, args.max_gpu)
    targets = {}
    anomalies = 0
    for g in range(0, len(items), args.group):
        batch = items[g:g + args.group]
        results = score_episodes_batched(model, tok, batch, args.device)
        for it, res in zip(batch, results):
            cands, lps = res
            if cands == "anomaly":
                anomalies += 1
                continue
            targets[it["draw_idx"]] = {"kind": it["family"],
                                       "cands": cands, "lp": lps}
        if (g // args.group) % 50 == 0:
            print(f"[wave-precompute] scored {min(g + args.group, len(items))}"
                  f"/{len(items)}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"meta": {"seed_data": args.seed_data,
                         "stream_seed": stream_seed,
                         "horizon": args.horizon,
                         "dose_mod": args.dose_mod,
                         "stats": stats, "anomalies": anomalies},
                "targets": targets}, args.out)
    print(f"[wave-precompute] written {args.out}: {len(targets)} targets, "
          f"{anomalies} anomalies")


if __name__ == "__main__":
    main()
