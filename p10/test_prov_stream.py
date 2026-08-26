"""P10 guard: ProvMixedStreamer is byte-identical to MixedStreamer, and
its provenance labels are consistent (answer token == captured episode's
answer at every supervised position) — with a negative control proving
the consistency check can fail.

Run: PYTHONPATH=. /data/alchemical-rabbit/bdh-poc/.venv/bin/python p10/test_prov_stream.py
Must end: ALL PROVENANCE TESTS PASS
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch                                               # noqa: E402
from p7.data import V                                      # noqa: E402
from p7.data_tasks import MixedStreamer                    # noqa: E402
from p10.prov_stream import ProvMixedStreamer              # noqa: E402

B, T = 16, 512


def stage(it: int):
    # train.py's REC-side curriculum for the mix recipe, verbatim
    if it < 2000:
        return (0, False)
    if it < 10000:
        return (round(8 * (it - 2000) / 8000), False)
    return (8, True)


def check_consistency(out, prov, draws) -> list[str]:
    """Violations between (x,y,m) and provenance labels."""
    viol = []
    (x, y, m) = out
    if prov["lane"] == "packed":
        for b in range(B):
            wd, wo = prov["windows"][b]
            for j in range(T):
                if m[b, j] != 1:
                    continue
                d, off = wd[j + 1], wo[j + 1]
                rec = draws[d]
                tok = V.itos[int(y[b, j])]
                if rec["kind"] == "rec":
                    if tok != rec["ep"]["answer"]:
                        viol.append(f"packed b{b} j{j}: y={tok!r} != "
                                    f"answer {rec['ep']['answer']!r}")
                elif rec["kind"] != "lm":
                    viol.append(f"packed b{b} j{j}: unexpected kind "
                                f"{rec['kind']}")
    else:
        for r, rec in enumerate(prov["rows"]):
            sup = (m[r] == 1).nonzero().flatten().tolist()
            if rec["kind"] == "u":
                if not sup:
                    viol.append(f"aligned r{r}: u row with no sup pos")
                    continue
                for j in sup:
                    if V.itos[int(y[r, j])] != rec["ep"]["answer"]:
                        viol.append(f"aligned r{r} j{j}: y != answer")
            elif rec["kind"] not in ("ff",):
                viol.append(f"aligned r{r}: unexpected kind {rec['kind']}")
    return viol


def run_identity(seed: int, steps: int):
    v = MixedStreamer(seed, mixture="mix")
    p = ProvMixedStreamer(seed, mixture="mix")
    n_packed = n_aligned = n_sup = 0
    for it in range(steps):
        st = stage(it)
        v.set_stage(*st)
        p.set_stage(*st)
        ov = v.batch(B, T, "cpu")
        op, prov = p.batch(B, T, "cpu")
        for a, c, name in zip(ov, op, ("x", "y", "m")):
            assert torch.equal(a, c), \
                f"seed {seed} it {it}: {name} mismatch"
        viol = check_consistency(op, prov, p.draws)
        assert not viol, f"seed {seed} it {it}: {viol[:3]}"
        n_packed += prov["lane"] == "packed"
        n_aligned += prov["lane"] == "aligned"
        n_sup += int(op[2].sum())
    return n_packed, n_aligned, n_sup


def negative_control():
    """Shifted provenance MUST fail the consistency check."""
    p = ProvMixedStreamer(10001, mixture="mix")
    got_packed_sup = False
    for it in range(400):
        p.set_stage(*stage(it))
        op, prov = p.batch(B, T, "cpu")
        if prov["lane"] != "packed" or int(op[2].sum()) == 0:
            continue
        got_packed_sup = True
        wd, wo = prov["windows"][0]
        shifted = {"lane": "packed",
                   "windows": [(wd[1:] + wd[:1], wo)] + prov["windows"][1:]}
        viol = check_consistency(op, shifted, p.draws)
        assert viol, "negative control: shifted provenance NOT detected"
        return True
    assert got_packed_sup, "no packed supervised window in 400 steps"


def main():
    neg = negative_control()
    print(f"negative control: detected={neg}")
    for seed, steps in ((10001, 4000), (20001, 12000)):
        np_, na, ns = run_identity(seed, steps)
        print(f"seed {seed}: {steps} steps byte-identical; "
              f"packed={np_} aligned={na} supervised_pos={ns}")
    print("ALL PROVENANCE TESTS PASS")


if __name__ == "__main__":
    main()
