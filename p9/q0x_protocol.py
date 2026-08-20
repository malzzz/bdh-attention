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

    def sha(self):
        blob = json.dumps(asdict(self), sort_keys=True, default=list)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def stamp(self, **extra):
        """The `design` block every runner must write into its artifact."""
        return {**asdict(self), "sha": self.sha(), **extra}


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
