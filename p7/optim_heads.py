"""Optimizer-arm hooks, adopted from the optimizer detour
(2026-08-28, coordinator-approved; detour repo
/data/alchemical-rabbit/bdh-optimizers, verdict in its NOTEBOOK
entry 008: muon 4/4 vs adamw 1/4 vs soap 0/4 on the f3 binding
transition). Bit-exact equivalence obligations against the vendored
optimizers passed there; the construction below for --optimizer adamw
is byte-identical to the line in train.py it replaces.

Arms:
  adamw  — the parent program's optimizer, verbatim (upstream
           train.py:1090-1091). The identity reference.
  sgdm   — torch SGD, momentum 0.9, wd 0.1 (L2 form — SGD has no
           decoupled decay; logged).
  muon   — vendor Muon (Newton-Schulz orthogonalized momentum) on all
           non-I/O weight tensors; AdamW sidecar for embed/lm_head.
  soap   — vendor SOAP (Shampoo-factor eigenbasis Adam) applied
           per-head on the 3D encoder tensors; AdamW sidecar for
           embed/lm_head AND the decoder (SOAP's per-step eigenbasis
           update on an 8192-dim Kronecker factor is compute-
           prohibitive at our step budget; Muon's Newton-Schulz is
           matmul-only there — the coverage asymmetry is registered,
           not designed).

BDH head-stacked tensors. The f3 organism's two largest parameters
(encoder, encoder_v) are 3D: (heads=8, 256, 1024). Both vendor
optimizers require 2D parameters, so:

  - MuonBdh overrides the vendor's documented N-D extension point
    (OrthogonalizedOptimizer.orthogonalize) and orthogonalizes each
    head slice independently. 2D parameters go through the vendor
    path unchanged.
  - SOAPHeads wraps head slices as proxy Parameters that SHARE STORAGE
    with the parent tensor's slices, and steps them through a real,
    unmodified vendor SOAP. Updates land in the parent tensor by
    construction; no SOAP math is re-implemented here.

Sidecar: AdamW(lr=SIDECAR_LR fixed, betas=(0.9,0.95), wd=0.1) on the
I/O tensors; the trainer's cosine schedule writes only the PRIMARY
optimizer's param_groups (CompositeOptimizer.param_groups exposes the
primary only), so the sidecar keeps its fixed lr for the whole run —
registered in the pre-registration.

Equivalence obligations: the detour repo's opt/test_opt_equivalence.py
(MuonBdh == vendor Muon on 2D; SOAPHeads == vendor SOAP on 2D; the 3D
paths reduce to the 2D paths slice-wise) passed against this identical
vendored pin; re-run there after any change to this file or the vendor.
"""
from __future__ import annotations

import torch

from emerging_optimizers.legacy_soap.soap import SOAP
from emerging_optimizers.orthogonalized_optimizers.muon import Muon

# the parent program's AdamW recipe (upstream train.py:1090-1091)
ADAMW_KW = dict(betas=(0.9, 0.95), weight_decay=0.1)
# fixed sidecar lr for the matrix arms (pre-registered; the cosine
# schedule never touches the sidecar)
SIDECAR_LR = 2e-3
# I/O tensors never go to a matrix optimizer (vendor Muon docstring:
# not for embeddings or the final FC layer)
SIDECAR_NAMES = frozenset({"embed.weight", "lm_head.weight"})

MUON_KW = dict(momentum=0.95, weight_decay=0.01,
               coefficient_type="quintic", num_ns_steps=5,
               scale_mode="spectral", extra_scale_factor=1.0,
               use_syrk=False)
SOAP_KW = dict(betas=(0.9, 0.95), shampoo_beta=0.95, eps=1e-8,
               weight_decay=0.01)


class MuonBdh(Muon):
    """Vendor Muon + per-head-slice orthogonalization for 3D params."""

    def orthogonalize(self, p: torch.Tensor, grad: torch.Tensor,
                      **kwargs) -> torch.Tensor:
        if grad.ndim == 3:
            return torch.stack(
                [self.scaled_orthogonalize_fn(g) for g in grad])
        return super().orthogonalize(p, grad, **kwargs)


class SOAPHeads(SOAP):
    """Vendor SOAP over head slices of 3D params via storage-sharing
    proxy Parameters; 2D params are stepped in place. The constructor
    accepts the raw leaf parameters of the model subset."""

    def __init__(self, params, lr: float, **kwargs):
        self._proxied: list[tuple[torch.Tensor, list]] = []
        inner: list = []
        for p in params:
            if p.dim() == 2:
                inner.append(p)
            elif p.dim() == 3:
                proxies = [torch.nn.Parameter(p.data[h])
                           for h in range(p.shape[0])]
                self._proxied.append((p, proxies))
                inner.extend(proxies)
            else:
                raise TypeError(
                    f"SOAPHeads supports 2D/3D params only, got {p.dim()}D")
        super().__init__(inner, lr, **kwargs)

    @torch.no_grad()
    def step(self, closure=None):
        for parent, proxies in self._proxied:
            if parent.grad is None:
                continue
            for h, px in enumerate(proxies):
                px.grad = parent.grad[h]
        return super().step(closure)


class CompositeOptimizer:
    """Primary (matrix optimizer) + AdamW sidecar, stepped together.

    param_groups exposes the PRIMARY groups only: the trainer writes
    g['lr'] = get_lr(it) over param_groups, and the sidecar's fixed lr
    is pre-registered to never follow the schedule.
    """

    def __init__(self, name: str, primary, sidecar):
        self.name, self.primary, self.sidecar = name, primary, sidecar

    @property
    def param_groups(self):
        return self.primary.param_groups

    def zero_grad(self):
        self.primary.zero_grad()
        self.sidecar.zero_grad()

    def step(self):
        self.primary.step()
        self.sidecar.step()

    def state_dict(self):
        return {"primary": self.primary.state_dict(),
                "sidecar": self.sidecar.state_dict()}

    def load_state_dict(self, sd):
        self.primary.load_state_dict(sd["primary"])
        self.sidecar.load_state_dict(sd["sidecar"])


def _partition(model):
    """(matrix_params, sidecar_params, report) for the f3 organism."""
    matrix, sidecar, report = [], [], []
    for name, p in model.named_parameters():
        assert p.dim() in (2, 3), f"unexpected param rank: {name} {p.dim()}D"
        if name in SIDECAR_NAMES:
            sidecar.append(p)
            report.append(f"{name} {tuple(p.shape)} -> sidecar (I/O)")
        else:
            matrix.append(p)
            report.append(f"{name} {tuple(p.shape)} -> matrix")
    return matrix, sidecar, report


def build_optimizers(args, model):
    """Single optimizer-construction site for opt/train_opt.py.

    Returns the optimizer the training loop steps (a stdlib optimizer
    for adamw/sgdm — structurally identical to upstream for adamw — or
    a CompositeOptimizer for the matrix arms) plus a human-readable
    partition report for the run log.
    """
    if args.optimizer == "adamw":
        # upstream train.py:1090-1091, verbatim
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                betas=(0.9, 0.95), weight_decay=0.1)
        return opt, [f"adamw: all params, lr={args.lr} (upstream recipe)"]
    if args.optimizer == "sgdm":
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                              weight_decay=0.1)
        return opt, [f"sgdm: all params, lr={args.lr} momentum=0.9 "
                     "wd=0.1 (L2 form)"]

    matrix, sidecar, report = _partition(model)
    sidecar_opt = torch.optim.AdamW(sidecar, lr=SIDECAR_LR, **ADAMW_KW)
    if args.optimizer == "muon":
        primary = MuonBdh(matrix, lr=args.lr, **MUON_KW)
    elif args.optimizer == "soap":
        heads_only = [p for p in matrix if p.dim() == 3]
        flat = [p for p in matrix if p.dim() == 2]
        for name, p in model.named_parameters():
            if name not in SIDECAR_NAMES and p.dim() == 2:
                sidecar_opt.add_param_group({"params": [p]})
                report.append(f"{name}: decoder-class 2D -> sidecar "
                              "(SOAP eigenbasis cost, entry 002)")
        assert heads_only, "soap arm: no head-stacked params found"
        primary = SOAPHeads(heads_only, lr=args.lr, **SOAP_KW)
    else:
        raise SystemExit(f"unknown --optimizer {args.optimizer!r}")
    return CompositeOptimizer(args.optimizer, primary, sidecar_opt), report
