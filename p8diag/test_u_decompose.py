"""CPU self-test for p8diag/u_decompose.py — no GPU, no checkpoint.

The tool is a pure function from (episodes, one emitted token per
episode) to a decomposition, so its ground truth is available in closed
form: feed it a readout's OWN emissions and the decomposition must
recover that readout exactly. That is what test_recovers_readouts does,
on the frozen primary cell and all five plain load-sweep cells.

  PYTHONPATH=. python p8diag/test_u_decompose.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from p7.data_tasks import V31, u_eval_episodes                # noqa: E402
from p7.gates import U_GATE_DECOR, U_SEED_OFF                 # noqa: E402
from p8diag.u_decompose import (CATS, GOLD_CAT, NONCES,       # noqa: E402
                                READOUTS, SPLITS, categorize,
                                decompose, episode_labels,
                                readout_preds, split_index,
                                synthetic_tokens)
from p8diag.u_loadsweep import (LOAD_SWEEP, PRIMARY, SEED_BASE,  # noqa: E402
                                cell_envelope, readout_scores)

CELLS = [PRIMARY] + LOAD_SWEEP
N = 256


def cell_eps(K: int, R: int, n: int = N):
    return u_eval_episodes(SEED_BASE + U_SEED_OFF + 10 * K + R, K, R, n,
                           decor_frac=U_GATE_DECOR)


def test_taxonomy_partitions_the_vocabulary():
    """§A3C.3(c)'s six categories are exhaustive and mutually exclusive
    over the WHOLE vocabulary, on every plain cell — the residual
    ('other in-episode value' + the two out-of-episode categories) is
    what makes the decomposition a decomposition and not a nearest-
    member label."""
    for K, R in CELLS:
        for ep in cell_eps(K, R, 32):
            lab = episode_labels(ep)
            vals = ep["a_vals"] + [v for _, v in ep["d_pairs"]]
            assert len(set(vals)) == len(vals), \
                "episode value draws are not distinct — the taxonomy " \
                "would be ambiguous"
            assert set(lab) == set(vals), (sorted(lab), sorted(vals))
            seen = {c: 0 for c in CATS}
            for tok in V31.stoi:
                c = categorize(ep, tok, lab)
                assert c in CATS, c
                seen[c] += 1
            assert sum(seen.values()) == len(V31.stoi)
            assert seen["latest-chain"] == 1
            assert seen["superseded"] == len(ep["a_vals"]) - 1 == ep["R"]
            assert seen["probed-distractor"] == (
                1 if ep["probe_kind"] == "retain" else 0)
            assert seen["other-in-episode"] == (
                ep["K"] - 1 - seen["probed-distractor"])
            assert seen["out-of-episode-nonce"] == len(NONCES) - len(vals)
            # the gold answer's category is the one §A3C.3(c) implies
            assert categorize(ep, ep["answer"], lab) == \
                GOLD_CAT[ep["probe_kind"]]
    print("taxonomy OK: the six §A3C.3(c) categories partition the "
          f"{len(V31.stoi)}-token vocabulary on every plain cell, and "
          "the gold answer lands in the category the split implies")


def test_readout_preds_match_committed_scores():
    """The per-token form of the family reproduces the committed
    EM-level implementation on every episode of every plain cell:
    score(readout) == P(readout emits the gold answer). This is what
    makes this tool's columns commensurable with PART A."""
    for K, R in CELLS:
        for ep in cell_eps(K, R, 64):
            pr = readout_preds(ep)
            ref = readout_scores(ep)
            for k in READOUTS:
                assert abs(sum(pr[k].values()) - 1.0) < 1e-12, \
                    f"{k} is not a distribution over emissions"
                assert abs(pr[k].get(ep["answer"], 0.0) - ref[k]) < 1e-12, \
                    f"{k}: {pr[k].get(ep['answer'], 0.0)} != {ref[k]}"
    print("family OK: per-token readouts reproduce the committed "
          "readout_scores on every episode of all six plain cells")


def test_recovers_readouts():
    """End-to-end ground truth: decompose a readout's own emissions and
    the tool must return agreement 1.000 with that readout, an EM triple
    equal to its committed triple, L-inf 0.000 to itself, and — for the
    two readouts whose emission has a fixed category — the taxonomy that
    category implies."""
    for K, R in CELLS:
        eps = cell_eps(K, R)
        counts, env, w3, facts = cell_envelope(K, R, N)
        assert tuple(len(split_index(eps)[s]) for s in SPLITS) == counts
        for name in ("keyed-oracle", "chain-latest", "emit-latest",
                     "emit-first", "lookback-w2", "lookback-w3"):
            d = decompose(eps, synthetic_tokens(eps, name, 0))
            for s in SPLITS:
                sp = d["splits"][s]
                assert abs(sp["agree"][name] - 1.0) < 1e-12, \
                    f"{name} on K{K}R{R}/{s}: agreement {sp['agree'][name]}"
                assert abs(sp["em"] - sp["score"][name]) < 1e-12, \
                    f"{name} on K{K}R{R}/{s}: EM {sp['em']} != its own " \
                    f"score {sp['score'][name]}"
            assert d["linf"][name] < 1e-12
            # `nearest` is every readout at the minimum, not one picked by
            # list order: on the primary cell lookback-w3 and keyed-oracle
            # emit identical tokens, so both must be named.
            assert name in d["nearest"]
            assert all(d["linf"][k] < 1e-12 for k in d["nearest"])
        # keyed-oracle IS the task: EM 1.000 on all three splits, and
        # every emission lands in the split's gold category.
        d = decompose(eps, synthetic_tokens(eps, "keyed-oracle", 0))
        for s in SPLITS:
            assert d["splits"][s]["em"] == 1.0, (K, R, s)
            assert d["splits"][s]["cats"][GOLD_CAT[s]] == 1.0
        # chain-latest never reads the key: on `retain` it emits the
        # chain's latest value on every episode (0.000 EM there) — the
        # SH-U1 shortcut, and the sharpest taxonomy signature there is.
        d = decompose(eps, synthetic_tokens(eps, "chain-latest", 0))
        assert d["splits"]["retain"]["cats"]["latest-chain"] == 1.0
        assert d["splits"]["retain"]["em"] == 0.0
        assert d["splits"]["latest"]["em"] == 1.0
    print("recovery OK: on all six plain cells the decomposition "
          "recovers the readout that generated the emissions (agreement "
          "1.000, L-inf 0.000, taxonomy as implied)")


def test_structurally_impossible_categories_are_not_zeros():
    """A category with no candidate token can only score 0.000, and a
    0.000 printed beside real fractions reads as a finding. Two are
    structural: there is no probed distractor on a `latest` episode at
    all, and at K=2 the only distractor IS the probed one, so `retain`
    has no 'other in-episode value' to emit. Those cells must be marked
    unreachable, and the reachable ones must not be."""
    for K, R in CELLS:
        eps = cell_eps(K, R, 64)
        d = decompose(eps, synthetic_tokens(eps, "keyed-oracle", 0))
        for s in SPLITS:
            r = d["splits"][s]["reach"]
            assert r["latest-chain"] and r["superseded"]
            assert r["out-of-episode-nonce"] and r["non-nonce"]
            assert r["probed-distractor"] == (s == "retain"), (K, R, s)
            assert r["other-in-episode"] == (K > 2 or s != "retain"), \
                (K, R, s)
            for c in CATS:
                assert r[c] or d["splits"][s]["cats"][c] == 0.0
    print("reachability OK: probed-distractor is marked unreachable on "
          "latest/decor and other-in-episode on retain at K=2, so no "
          "structural zero can be read as a measurement")


def test_key_blind_signature_is_visible():
    """The three signatures §A3C.3(c) cares about are separable in the
    output. Measured here on the primary cell, not asserted in prose:

      uniform key-blindness  a key-blind guesser's retain EM sits at the
                             cell's key-blind envelope, its emissions
                             spread over the in-episode value categories,
                             and probed-distractor share on retain is at
                             the blind baseline (== uniform-value's own
                             retain score).
      chain-tracking         chain-latest emits latest-chain on 100% of
                             retain episodes: a signature no aggregate EM
                             carries.
      partial key reading    lookback-w2 lifts retain EM well above the
                             blind baseline while staying below the
                             keyed oracle."""
    eps = cell_eps(*PRIMARY)
    _, env, w3, _ = cell_envelope(*PRIMARY, N)
    uni = decompose(eps, synthetic_tokens(eps, "uniform-value", 7))
    chain = decompose(eps, synthetic_tokens(eps, "chain-latest", 0))
    w2 = decompose(eps, synthetic_tokens(eps, "lookback-w2", 0))
    oracle = decompose(eps, synthetic_tokens(eps, "keyed-oracle", 0))

    ur = uni["splits"]["retain"]
    assert ur["cats"]["probed-distractor"] == ur["em"]
    assert abs(ur["em"] - ur["score"]["uniform-value"]) < 0.15, \
        "a uniform guesser's realized retain EM is far from its own " \
        f"expectation ({ur['em']} vs {ur['score']['uniform-value']})"
    assert ur["cats"]["out-of-episode-nonce"] == 0.0
    assert ur["cats"]["non-nonce"] == 0.0
    # it spreads: no single category holds the whole mass
    assert max(ur["cats"].values()) < 0.75, ur["cats"]

    cr = chain["splits"]["retain"]
    assert cr["cats"]["latest-chain"] == 1.0 and cr["em"] == 0.0
    assert max(ur["cats"], key=ur["cats"].get) != "latest-chain" or \
        ur["cats"]["latest-chain"] < cr["cats"]["latest-chain"]

    assert w2["splits"]["retain"]["em"] > ur["em"] + 0.10
    assert w2["splits"]["retain"]["em"] < oracle["splits"]["retain"]["em"]
    print("signatures OK on the primary cell: key-blind guessing "
          f"(retain EM {ur['em']:.3f}, spread over in-episode values), "
          f"chain-tracking (latest-chain share {cr['cats']['latest-chain']:.3f} "
          f"on retain), partial key reading (w2 retain EM "
          f"{w2['splits']['retain']['em']:.3f} vs oracle "
          f"{oracle['splits']['retain']['em']:.3f}); cell key-blind "
          f"envelope {env[1]:.3f}, w3 ceiling {w3[1]:.3f}")


def test_bimodal_population_is_visible_where_a_mean_hides_it():
    """A mean can hide a subpopulation that solved it. Two synthetic
    populations with the SAME retain EM — one where every episode is
    answered by a key-blind guess, one where a fraction of episodes are
    answered by the oracle and the rest emit a fixed wrong category —
    must be distinguishable in the output. They are, in the taxonomy:
    the mixture's residual concentrates in one category."""
    eps = cell_eps(*PRIMARY)
    blind = synthetic_tokens(eps, "uniform-value", 3)
    oracle = synthetic_tokens(eps, "keyed-oracle", 0)
    chain = synthetic_tokens(eps, "chain-latest", 0)
    d_blind = decompose(eps, blind)
    target = d_blind["splits"]["retain"]["em"]

    ret = split_index(eps)["retain"]
    mix = list(chain)
    for j, i in enumerate(ret):            # solve a leading fraction
        if (j + 1) / len(ret) <= target:
            mix[i] = oracle[i]
    d_mix = decompose(eps, mix)
    a, b = d_mix["splits"]["retain"], d_blind["splits"]["retain"]
    assert abs(a["em"] - b["em"]) <= 1.0 / len(ret) + 1e-12, \
        f"the two populations were not matched on EM: {a['em']} {b['em']}"
    assert a["cats"]["latest-chain"] > 0.5 > b["cats"]["latest-chain"], \
        "a solved-plus-chain population is indistinguishable from a " \
        "key-blind one in the taxonomy — the instrument is blind to " \
        "the subpopulation split it exists to show"
    print("bimodality OK: two populations matched on retain EM "
          f"({a['em']:.3f}) separate in the taxonomy — latest-chain "
          f"share {a['cats']['latest-chain']:.3f} (solved + chain) vs "
          f"{b['cats']['latest-chain']:.3f} (uniformly key-blind)")


def test_decision_free():
    """The instrument must not be able to adjudicate. Nothing it returns
    or prints may be a verdict, and it must not import the licensing
    classifier."""
    import inspect

    import p8diag.u_decompose as u

    d = decompose(cell_eps(*PRIMARY, 64),
                  synthetic_tokens(cell_eps(*PRIMARY, 64),
                                   "keyed-oracle", 0))
    banned = {"class", "verdict", "L0", "L1", "L2", "pass", "fail",
              "fired", "green", "halt", "bar", "margin"}
    assert not (banned & set(d)), banned & set(d)
    src = inspect.getsource(u)
    assert "classify" not in src, \
        "u_decompose imports or defines a classifier — §A3C.3(c) makes " \
        "it decision-free"
    assert "sys.exit" not in src and "return 1" not in src, \
        "u_decompose returns a status — it has no verdict to report"
    print("decision-free OK: no verdict key, no classifier, no status "
          "exit (§A3C.3(c))")


if __name__ == "__main__":
    test_taxonomy_partitions_the_vocabulary()
    test_readout_preds_match_committed_scores()
    test_recovers_readouts()
    test_structurally_impossible_categories_are_not_zeros()
    test_key_blind_signature_is_visible()
    test_bimodal_population_is_visible_where_a_mean_hides_it()
    test_decision_free()
    print("ALL U-DECOMPOSE TESTS PASS")
