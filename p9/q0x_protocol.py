import re
"""THE single owner of every pre-registered Q-0x constant.

No other module in `p9/` may spell one of these as a literal.

WHY THIS EXISTS
---------------
The constants were spelled as literals in at least eight places and, worse,
as DEFAULT ARGUMENT VALUES one keyword away from every reported number:

    q0x_survival.py:66    RMST_TAU = 512   <- superseded by protocol S9
    q0x_geometry.py:74    TAU = 384
    q0x_cluster_power.py  TAU = 384        <- a third independent literal

`summarise(..., tau=RMST_TAU)` therefore put a **withdrawn** horizon one
keyword away from every reported number, and `population()` had no `tau`
parameter at all, so a caller who knew about the amendment could not have
overridden it. 512 exceeds the largest observation any unit can supply
(max window 503), so any call that omitted `tau=384` silently returned an
RMST extrapolated for every unit.

The shipped geometry result was clean only because `q0x_geometry.py`
happened to pass `tau=` explicitly at every call site. That is vigilance,
not architecture.

HOW THIS FAILS CLOSED
---------------------
1. Consumers take these **keyword-only and required**, so "silently
   inherited the stale value" stops being expressible — it is a
   `TypeError` at call time, not a wrong number in a document.
2. `DESIGN` is a frozen dataclass: a runtime monkey-patch raises
   `FrozenInstanceError` rather than quietly taking effect.
3. Every runner stamps `DESIGN.sha()` into its artifact; every reader
   asserts the artifact's sha equals the current one, so a re-analysis
   under a changed constant raises `ProtocolDrift` instead of producing a
   number that mixes two protocols.

An amendment now edits exactly one line here, and `git blame` on that line
IS the amendment record — which also discharges the O-17 ordering problem,
because the constant's commit is separable from the results commit.
"""
from dataclasses import dataclass, asdict
import hashlib
import json


class ProtocolDrift(RuntimeError):
    """An artifact was produced under a different protocol than the current one."""


@dataclass(frozen=True)
class Design:
    # --- horizons -----------------------------------------------------
    # TAU was 512 until protocol S9 (2026-08-20). 512 was never achievable:
    # documents are 512 tokens, so no unit can supply evidence at 512.
    TAU: int = 384
    HORIZONS: tuple = (2, 8, 32, 128, 256)
    QUANTILES: tuple = (0.10, 0.25, 0.50, 0.75, 0.90)

    # --- measurement --------------------------------------------------
    THRESH: float = 0.5           # "the write is gone" criterion. S3 sweep: NOT stable.
    STARTS: tuple = (8, 16, 32, 64)
    SEQ_LEN: int = 512

    # --- decision rule (S8) -------------------------------------------
    IMPORTANT: float = 2.0
    EQUIV_LO: float = 0.80
    EQUIV_HI: float = 1.25
    ALPHA: float = 0.05

    # --- SECONDARY decision rule (S8), previously prose-only -----------
    # S8: "Survival at h = 32 and h = 128, in percentage points: important
    # if the CI excludes +-15 pp at either horizon; small if it lies inside
    # +-5 pp at both." It was restated in the runner docstring and NEVER
    # implemented, so no artifact carried a secondary verdict and the rule
    # was a post-hoc reading rather than a pre-registered one.
    SEC_HORIZONS: tuple = (32, 128)
    SEC_IMPORTANT_PP: float = 15.0
    SEC_EQUIV_PP: float = 5.0

    # --- arms ---------------------------------------------------------
    ARMS: tuple = ("observed", "centred", "whitened", "isotropic", "shuffled")
    PRIMARY_ARM: str = "isotropic"

    def window(self, start, seq_len=None):
        """Steps observable after a write at `start`. TAU must fit inside."""
        return (seq_len or self.SEQ_LEN) - 1 - start

    def verdict(self, lo, hi):
        """THE pre-registered decision rule. One spelling, repo-wide."""
        if lo is None or hi is None:
            return "unresolved"
        if lo >= self.IMPORTANT:
            return "important"
        if lo >= self.EQUIV_LO and hi <= self.EQUIV_HI:
            return "small"
        return "unresolved"

    def secondary_verdict(self, cis):
        """THE pre-registered secondary rule. One spelling, repo-wide.

        cis: {horizon: (lo, hi)} for the arm-minus-observed survival
        difference, in PERCENTAGE POINTS.
        """
        hs = list(self.SEC_HORIZONS)
        if any(h not in cis or cis[h] is None or cis[h][0] is None
               for h in hs):
            return "unresolved"
        if any(cis[h][0] > self.SEC_IMPORTANT_PP
               or cis[h][1] < -self.SEC_IMPORTANT_PP for h in hs):
            return "important"
        if all(cis[h][0] >= -self.SEC_EQUIV_PP
               and cis[h][1] <= self.SEC_EQUIV_PP for h in hs):
            return "small"
        return "unresolved"

    def sha(self):
        blob = json.dumps(asdict(self), sort_keys=True, default=list)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def stamp(self, **extra):
        """The `design` block every runner must write into its artifact."""
        return {**asdict(self), "sha": self.sha(), **extra}


# ---------------------------------------------------------------------------
# ARM REGISTRY (architecture change 3)
# ---------------------------------------------------------------------------
# An arm used to be a bare string in a tuple, with its behaviour scattered
# through make_arm() and a special case in the run loop. Nothing stated what
# an arm was allowed to change, or where it was allowed to get its randomness.
# Two defects shared that root:
#   * the isotropic arm was ONE draw, so its Monte-Carlo variability appeared
#     in no interval;
#   * the shuffled permutation was drawn per (layer, start) -- ABOVE the
#     clustering unit, where a cluster bootstrap cannot see it at all.
# Both are now expressible as declared properties, and violations are
# checkable rather than latent.


@dataclass(frozen=True)
class Arm:
    """What an arm may change, and where its randomness comes from.

    draw_scope
        "none"       deterministic; no randomness to propagate
        "per_unit"   drawn per (document, head) -- at or BELOW the cluster
        "replicated" drawn once per realisation; N realisations must be
                     resampled inside the bootstrap
        "above_unit" ILLEGAL: drawn above the resampling unit, therefore
                     invisible to the interval. Named so it can be rejected.
    breaks
        properties of the real model this arm does NOT preserve. Declaring
        them is what turns "the isotropic arm silently destroys GQA key
        sharing" from a discovery into a lint check.
    """
    name: str
    draw_scope: str
    preregistered: bool
    breaks: frozenset = frozenset()
    note: str = ""

    def __post_init__(self):
        if self.draw_scope not in ("none", "per_unit", "replicated",
                                   "above_unit"):
            raise ValueError(f"{self.name}: unknown draw_scope {self.draw_scope}")

    @property
    def legal(self):
        return self.draw_scope != "above_unit"


ARM_REGISTRY = {
    "observed": Arm("observed", "none", True),
    "centred": Arm("centred", "none", True,
                   frozenset({"key_mean_direction"})),
    "whitened": Arm("whitened", "none", True,
                    frozenset({"key_mean_direction", "key_covariance"})),
    "isotropic": Arm("isotropic", "replicated", True,
                     frozenset({"key_mean_direction", "key_covariance",
                                "key_temporal_order", "gqa_key_sharing"}),
                     "draws 48 independent key heads where the model has 16 "
                     "shared across 3 value heads each; measured numerically "
                     "inert for this estimand, but it IS a fidelity break"),
    "shuffled": Arm("shuffled", "per_unit", True,
                    frozenset({"key_temporal_order"})),
    "nogeom": Arm("nogeom", "none", False,
                  frozenset({"delta_rule_projection"}),
                  "beta=0 on the operators: EXACT geometry removal, no draw, "
                  "and it sidesteps the GQA break entirely. POST-HOC."),
}


def check_arms(names):
    """Reject an arm drawn above the resampling unit, or one not registered."""
    for n in names:
        a = ARM_REGISTRY.get(n)
        if a is None:
            raise ValueError(f"unregistered arm {n!r}: declare it in "
                             f"ARM_REGISTRY with its draw_scope and breaks")
        if not a.legal:
            raise ValueError(
                f"arm {n!r} draws its randomisation ABOVE the resampling "
                f"unit, so a cluster bootstrap cannot see that variance. "
                f"Draw per unit, or replicate and resample the realisation.")
    return True


DESIGN = Design()


def check(artifact_design):
    """Reader-side gate. Raises rather than mixing two protocols."""
    got = (artifact_design or {}).get("sha")
    if got != DESIGN.sha():
        raise ProtocolDrift(
            f"artifact built under protocol sha={got!r}, current is "
            f"{DESIGN.sha()!r}. Re-run the producer, or check out the "
            f"protocol commit that produced it. Refusing to mix.")


def assert_tau_observable(tau=None, starts=None, seq_len=None):
    """TAU must lie inside EVERY unit's window, or it is partly assumption.

    This is the check whose absence made RMST(512) survive: with
    starts {8,16,32,64} the minimum window is 447, so 512 was unobservable
    for every unit while 384 is inside all of them.
    """
    d = DESIGN
    tau = d.TAU if tau is None else tau
    starts = d.STARTS if starts is None else starts
    worst = min(d.window(s, seq_len) for s in starts)
    if tau > worst:
        raise ValueError(
            f"tau={tau} exceeds the smallest observation window ({worst}, "
            f"from start={max(starts)}). Every unit would be extrapolated.")
    return worst


# Checkpoint artifacts the repo policy REQUIRES to be untracked. Anything else
# untracked is unexpected and, for a canonical capture, fails closed.
_CKPT = re.compile(r"\.(pt|ptw)(\.[A-Za-z0-9_]+)?$")


def _untracked(git):
    """Untracked workspace state, split into expected vs unexpected.

    Unexpected NAMES are recorded (sorted); expected checkpoint names are only
    counted, because stuffing every 40 GB artifact filename into every
    provenance block is noise.
    """
    names = [l[3:].strip() for l in git("status", "--porcelain").splitlines()
             if l.startswith("??")]
    ckpt = [x for x in names if _CKPT.search(x)]
    other = sorted(x for x in names if not _CKPT.search(x))
    return {"count": len(names), "allowed_checkpoint_count": len(ckpt),
            "unexpected_count": len(other), "unexpected_names": other[:64]}


def assert_clean_workspace(prov, waive=False):
    """Fail closed for a CANONICAL capture. Waivable, never silent."""
    u = prov.get("untracked", {})
    if prov.get("tracked_dirty"):
        raise SystemExit("provenance: tracked files differ from HEAD; commit "
                         "or pass an explicit waiver before a canonical run")
    if u.get("unexpected_count") and not waive:
        raise SystemExit("provenance: %d unexpected untracked file(s): %s"
                         % (u["unexpected_count"], u["unexpected_names"][:8]))
    return True


def provenance(argv=None, inputs=None):
    """D2/D3/D7/F1/F4 — the identity of everything that shaped these numbers.

    Filed because five separate obligations reduced to the same omission:
    an artifact that cannot say which code, which interpreter, which
    library versions or which upstream file produced it cannot be checked
    against anything. `q0x_streams.pt` recorded none of this, and the
    runner silently dropped `parquet` from what the capture did record.
    """
    import hashlib, os, platform, subprocess, sys, time
    def sha(p, n=1 << 20):
        try:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while (b := f.read(n)):
                    h.update(b)
            return h.hexdigest()[:16]
        except Exception:
            return None
    def git(*a):
        try:
            return subprocess.run(("git",) + a, capture_output=True, text=True,
                                  timeout=10).stdout.strip() or None
        except Exception:
            return None
    try:
        import torch as _t
        tv, cu = _t.__version__, getattr(_t.version, "cuda", None)
    except Exception:
        tv = cu = None
    try:
        import transformers as _tf
        tfv = _tf.__version__
    except Exception:
        tfv = None
    return {
        "git_rev": git("rev-parse", "HEAD"),
        # TWO DIFFERENT PROPERTIES, deliberately not merged.
        #
        #   tracked_dirty  -> implementation reproducibility. Every tracked
        #                     file that could constitute the committed
        #                     implementation matches HEAD.
        #   untracked      -> environmental contamination possibility. An
        #                     untracked file can still affect a run if anything
        #                     globs a directory or picks a "latest" checkpoint.
        #
        # The previous field was bool(git status --porcelain), which CLAUDE.md
        # makes permanently True: *.pt checkpoints must live in the tree and
        # must never be committed. A flag that cannot return False is not a
        # conservative check, it is a non-informative one -- worse than absent,
        # because it looks like evidence. Note *.pt is gitignored but *.pt.prev
        # is NOT matched by that pattern, which is why rotations surface here.
        "tracked_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "untracked": _untracked(git),
        "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": list(argv if argv is not None else sys.argv),
        # F4: the repo mandates the bdh-poc venv; the Qwen captures need the
        # qua-moe venv for pyarrow. Record which one actually ran.
        "interpreter": sys.executable,
        "python": platform.python_version(),
        "torch": tv, "torch_cuda": cu, "transformers": tfv,
        "host": platform.node(),
        # D7: never drop an input identity an upstream stage recorded.
        "inputs": {k: {"path": v, "sha256_16": sha(v)}
                   for k, v in (inputs or {}).items()},
    }
