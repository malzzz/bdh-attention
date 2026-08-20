"""PAR behavioural state graph — descriptive before explanatory.

Treat each training trajectory as movement through a DISCRETE behavioural
state space and ask how the graphs differ. No vocabulary is imposed: not
basin, not interference, not representation, not mechanism. Just:

    here is the observed behavioural state graph under training;
    how do the graphs differ?

  node    competence vector c_t = [1(gate_par_k_c > tau)] over the law's
          logged cells, fixed width (4 bits at k_hi=8, 6 at k_hi=16)
  edge    an observed transition between consecutive gates
  weights node = occupancy in gates, edge = transition count

THRESHOLD STABILITY. The graph is built at tau in {0.80, 0.90, 0.95}, not
to pick the prettiest, but to test whether the topology being described
survives the choice. 0.9 is the criterion bar and would otherwise become
the next hidden instrument assumption.

THE PRIMARY COMPARISON is the SUPPORT DIFFERENCE, not a scalar: which
states and edges occur in one architecture's graph and never anywhere in
the other's, across all twelve matched trajectories. A support difference
is far more interpretable than "which has more entropy".

Then, so thresholding cannot manufacture the result, the CONTINUOUS
scores at every gate assigned to an architecture-exclusive state are
printed, and the margin to the threshold is reported.

Run: PYTHONPATH=. python p9/par_state_graph.py
"""
import glob
import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAUS = (0.80, 0.90, 0.95)

CELLS = {
    ("gptrope", 16): [f"par_curr_s{i}" for i in range(6)],
    ("bdh", 16): ["par_curr_bdh_pilot"] + [f"par_curr_bdh_s{i}" for i in (1, 2, 3)]
                 + [f"par_basin_bdh16_s{i}" for i in (4, 5)],
    ("gptrope", 8): [f"par_shrink_s{i}" for i in range(6)],
    ("bdh", 8): [f"par_shrink_bdh_s{i}" for i in (0, 1)]
                + [f"par_basin_bdh8_s{i}" for i in (2, 3, 4, 5)],
}
ODD = {3, 7, 15}


def load(tag):
    fs = (glob.glob(os.path.join(ROOT, f"results/p8/{tag}.*.jsonl"))
          + glob.glob(os.path.join(ROOT, f"results/p9/{tag}.*.jsonl")))
    if not fs:
        return None
    g = [json.loads(l) for l in open(fs[0])]
    return [r for r in g if r.get("it") is not None]


def cells_of(rows):
    return sorted(int(k.split("k")[-1]) for k in rows[0]
                  if k.startswith("gate_par_k"))


def vec(r, ks, tau):
    return tuple(1 if (r.get(f"gate_par_k{k}") or 0.0) > tau else 0 for k in ks)


def label(v, ks):
    """Human-readable: which cells are competent."""
    on = [str(k) for k, b in zip(ks, v) if b]
    return "{" + ",".join(on) + "}" if on else "{}"


def classify(v, ks):
    on_odd = any(b for k, b in zip(ks, v) if k in ODD)
    on_even = any(b for k, b in zip(ks, v) if k not in ODD)
    if on_odd and on_even:
        return "mixed"           # at least one of each parity class
    if on_odd or on_even:
        return "single-parity"   # a pure parity-phase state
    return "null"


def build(tags, tau):
    nodes, edges, cont = Counter(), Counter(), defaultdict(list)
    ks_all = None
    for t in tags:
        rows = load(t)
        if not rows:
            continue
        ks = cells_of(rows)
        ks_all = ks
        prev = None
        for r in rows:
            v = vec(r, ks, tau)
            nodes[v] += 1
            cont[v].append(tuple(round(r.get(f"gate_par_k{k}") or 0.0, 4)
                                 for k in ks))
            if prev is not None:
                edges[(prev, v)] += 1
            prev = v
    return nodes, edges, cont, ks_all


def entropy(counter):
    tot = sum(counter.values())
    if not tot:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in counter.values() if c)


def sccs(edges, nodes):
    """Tarjan, iterative, on the observed transition graph."""
    adj = defaultdict(set)
    for (a, b) in edges:
        adj[a].add(b)
    idx, low, on, stack, out = {}, {}, set(), [], []
    counter = itertools.count()
    for root in nodes:
        if root in idx:
            continue
        work = [(root, iter(adj[root]))]
        idx[root] = low[root] = next(counter)
        stack.append(root)
        on.add(root)
        while work:
            node, it = work[-1]
            adv = False
            for w in it:
                if w not in idx:
                    idx[w] = low[w] = next(counter)
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(adj[w])))
                    adv = True
                    break
                if w in on:
                    low[node] = min(low[node], idx[w])
            if adv:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == idx[node]:
                comp = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp.append(w)
                    if w == node:
                        break
                out.append(comp)
    return out


def main():
    for tau in TAUS:
        print("=" * 78)
        print(f"tau = {tau:.2f}")
        print("=" * 78)
        for kh in (16, 8):
            G = build(CELLS[("gptrope", kh)], tau)
            B = build(CELLS[("bdh", kh)], tau)
            ks = G[3] or B[3]
            print(f"\n--- k_hi = {kh}   cells {ks}")
            print(f"{'arm':10s} {'gates':>6s} {'states':>7s} {'edges':>6s} "
                  f"{'H(node)':>8s} {'H(edge)':>8s} {'SCC>1':>6s} "
                  f"{'mixed':>8s} {'1-parity':>9s}")
            for nm, (nodes, edges, cont, _) in (("gptrope", G), ("bdh", B)):
                tot = sum(nodes.values())
                mix = sum(c for v, c in nodes.items() if classify(v, ks) == "mixed")
                sing = sum(c for v, c in nodes.items()
                           if classify(v, ks) == "single-parity")
                comps = [c for c in sccs(edges, nodes) if len(c) > 1]
                print(f"{nm:10s} {tot:6d} {len(nodes):7d} {len(edges):6d} "
                      f"{entropy(nodes):8.3f} {entropy(edges):8.3f} "
                      f"{len(comps):6d} {100*mix/max(tot,1):7.1f}% "
                      f"{100*sing/max(tot,1):8.1f}%")

            gn, bn = set(G[0]), set(B[0])
            only_b, only_g = bn - gn, gn - bn
            print(f"\n  SUPPORT DIFFERENCE")
            print(f"    states in BDH never in gptrope: {len(only_b)}")
            for v in sorted(only_b, key=lambda v: -B[0][v])[:8]:
                cls = classify(v, ks)
                print(f"      {label(v,ks):22s} occupancy {B[0][v]:4d}  [{cls}]")
            print(f"    states in gptrope never in BDH: {len(only_g)}")
            for v in sorted(only_g, key=lambda v: -G[0][v])[:8]:
                print(f"      {label(v,ks):22s} occupancy {G[0][v]:4d} "
                      f" [{classify(v,ks)}]")

            if tau == 0.90 and only_b:
                print(f"\n  THRESHOLD CHECK — continuous scores at gates in the")
                print(f"  top BDH-exclusive state (so the bar cannot manufacture it):")
                top = max(only_b, key=lambda v: B[0][v])
                obs = B[2][top][:6]
                print(f"    state {label(top,ks)} cells {ks}")
                for o in obs:
                    print(f"      {o}")
                mins = [min(x for x, b in zip(o, top) if b) for o in B[2][top]]
                mins.sort()
                print(f"    min score among ON cells, over {len(mins)} gates: "
                      f"p05 {mins[int(.05*(len(mins)-1))]:.3f}  "
                      f"median {mins[len(mins)//2]:.3f}  max {mins[-1]:.3f}")
                print(f"    (all are > tau by construction; the question is by "
                      f"how much)")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
