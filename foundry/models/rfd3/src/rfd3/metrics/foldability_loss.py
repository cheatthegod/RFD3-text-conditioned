"""Phase 1 self-consistency loss: Ramachandran-region foldability loss.

This loss penalizes per-residue (phi, psi) torsion pairs that fall outside
the loosely-defined Ramachandran-allowed region. It is intended as a soft
geometric prior to push generated backbones toward foldable conformations.

Design notes:
- Operates on the predicted denoised coordinates ``network_output["X_L"]``
  of shape ``[D, L_atom, 3]`` in the atom14 layout where for protein
  residues the canonical backbone atom indices are
  ``[0]=N, [1]=CA, [2]=C, [3]=O``.
- Phi for residue i requires C(i-1), N(i), CA(i), C(i).
  Psi for residue i requires N(i), CA(i), C(i), N(i+1).
  Boundary residues (no previous / no next residue in the same chain) are
  masked out.
- Only protein, non-virtual, non-ligand backbone atoms participate.
- Time-weighted: the loss is scaled by ``1 / (1 + sigma)`` so that high-noise
  steps barely contribute, while low-noise (near-clean) steps dominate. We
  also support a hard gate ``sigma < t_low_threshold``.
- Reduction: hinge penalty averaged over valid residues, then averaged over
  the diffusion batch.

The class follows the same ``forward(network_input, network_output, loss_input)``
signature used by the rest of the RFD3 loss aggregator (see
``rfd3.metrics.losses.DiffusionLoss``).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Atom14 backbone indices for protein residues (N, CA, C, O).
ATOM14_N = 0
ATOM14_CA = 1
ATOM14_C = 2

_PI = math.pi


def _dihedral(p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor) -> torch.Tensor:
    """Compute the dihedral angle (in radians) between four points.

    All inputs are tensors with the same broadcastable shape ``[..., 3]``.
    Uses ``torch.atan2`` so that gradients flow.
    """
    b0 = p1 - p0
    b1 = p2 - p1
    b2 = p3 - p2

    # Normalize the central bond
    b1_norm = b1 / (torch.linalg.norm(b1, dim=-1, keepdim=True) + 1e-8)

    # Project b0 and b2 onto the plane orthogonal to b1
    v = b0 - (b0 * b1_norm).sum(dim=-1, keepdim=True) * b1_norm
    w = b2 - (b2 * b1_norm).sum(dim=-1, keepdim=True) * b1_norm

    x = (v * w).sum(dim=-1)
    y = (torch.linalg.cross(b1_norm, v, dim=-1) * w).sum(dim=-1)
    return torch.atan2(y, x)


class RamachandranLoss(nn.Module):
    """Penalize (phi, psi) torsions that fall outside an allowed Ramachandran region.

    Args:
        weight: Multiplier applied to the final scalar loss.
        t_low_threshold: Only contribute (per-sample) when ``sigma < t_low_threshold``.
            If ``None`` or ``inf``, never gates by sigma threshold.
        helix_penalty_only: If True, penalize anything that is NOT in the alpha-helix
            box. Useful as a stronger inductive bias toward helices.
        time_weight: If True, scale by ``1 / (1 + sigma)`` in addition to the gate.
        helix_phi: ``(low, high)`` for the alpha-helix phi box (degrees).
        helix_psi: ``(low, high)`` for the alpha-helix psi box (degrees).
        beta_phi: ``(low, high)`` for the beta-sheet phi box (degrees).
        beta_psi: ``(low, high)`` for the beta-sheet psi box (degrees).
        margin_deg: Hinge soft-margin (degrees) outside the allowed boxes.
    """

    def __init__(
        self,
        weight: float = 0.1,
        t_low_threshold: float | None = 1.0,
        helix_penalty_only: bool = False,
        time_weight: bool = True,
        helix_phi: tuple[float, float] = (-90.0, -30.0),
        helix_psi: tuple[float, float] = (-90.0, 30.0),
        beta_phi: tuple[float, float] = (-180.0, -90.0),
        beta_psi: tuple[float, float] = (60.0, 180.0),
        margin_deg: float = 5.0,
        **_,
    ):
        super().__init__()
        self.weight = float(weight)
        self.t_low_threshold = (
            float(t_low_threshold) if t_low_threshold is not None else float("inf")
        )
        self.helix_penalty_only = bool(helix_penalty_only)
        self.time_weight = bool(time_weight)

        deg = _PI / 180.0
        self.register_buffer(
            "helix_phi", torch.tensor([helix_phi[0] * deg, helix_phi[1] * deg]), persistent=False
        )
        self.register_buffer(
            "helix_psi", torch.tensor([helix_psi[0] * deg, helix_psi[1] * deg]), persistent=False
        )
        self.register_buffer(
            "beta_phi", torch.tensor([beta_phi[0] * deg, beta_phi[1] * deg]), persistent=False
        )
        self.register_buffer(
            "beta_psi", torch.tensor([beta_psi[0] * deg, beta_psi[1] * deg]), persistent=False
        )
        self.margin = float(margin_deg) * deg

    @staticmethod
    def _hinge_outside_box(
        x: torch.Tensor,
        low: torch.Tensor,
        high: torch.Tensor,
        margin: float,
    ) -> torch.Tensor:
        """Distance (in radians) by which ``x`` lies outside ``[low, high]``,
        with a soft margin (no penalty within ``margin`` of the box)."""
        below = F.relu(low - x - margin)
        above = F.relu(x - high - margin)
        return below + above

    def _box_violation(
        self,
        phi: torch.Tensor,
        psi: torch.Tensor,
        phi_box: torch.Tensor,
        psi_box: torch.Tensor,
    ) -> torch.Tensor:
        """Per-residue violation distance from a single allowed box.

        Returns ``max(d_phi, d_psi)``-style hinge: the minimum L1 distance you
        would need to move (phi, psi) to land inside the box.
        """
        d_phi = self._hinge_outside_box(phi, phi_box[0], phi_box[1], self.margin)
        d_psi = self._hinge_outside_box(psi, psi_box[0], psi_box[1], self.margin)
        # An angle is inside iff both d_phi==0 and d_psi==0; use sum so gradient
        # flows on whichever axis is violated.
        return d_phi + d_psi

    def _build_protein_residue_index(
        self, network_input: dict, X_L: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Build per-residue (N, CA, C) coordinate tensors and a residue mask.

        Returns:
            N_res: ``[D, R, 3]`` or None if no protein residues
            CA_res: ``[D, R, 3]`` or None
            C_res: ``[D, R, 3]`` or None
            res_chain: ``[R]`` long tensor of asym_id per residue (for adjacency
                checks) or None
        """
        f = network_input["f"]
        if "atom_to_token_map" not in f:
            return None, None, None, None
        tok_idx = f["atom_to_token_map"].long()  # [L_atom]

        is_virtual = f.get("is_virtual", torch.zeros_like(tok_idx, dtype=torch.bool))
        is_protein_tok = f.get("is_protein", None)
        is_ligand_tok = f.get("is_ligand", None)

        n_tok = int(tok_idx.max().item()) + 1
        device = X_L.device

        # Build per-token N/CA/C atom indices by looking up the i-th atom of
        # each token. With atom14 layout, atoms within a token come in order.
        L_atom = tok_idx.shape[0]
        # Compute "atom-within-token" index using cumulative count per token.
        atom_in_tok = torch.zeros(L_atom, dtype=torch.long, device=device)
        if L_atom > 0:
            same_as_prev = torch.zeros(L_atom, dtype=torch.bool, device=device)
            same_as_prev[1:] = tok_idx[1:] == tok_idx[:-1]
            # Reset counter at each new token; cumulative sum within runs of True
            # equals (position within run).
            run_id = (~same_as_prev).long().cumsum(0) - 1  # [L_atom], 0..n_tok-1
            # Use a per-token base index: arange of positions, minus the start of each run
            base = torch.zeros(L_atom, dtype=torch.long, device=device)
            # First-occurrence position of each token in atom order
            first_pos = torch.full((n_tok,), -1, dtype=torch.long, device=device)
            arange = torch.arange(L_atom, device=device)
            # scatter: smallest atom-index for each tok
            first_pos = first_pos.scatter_reduce(
                0, run_id, arange, reduce="amin", include_self=False
            )
            atom_in_tok = arange - first_pos[run_id]

        # Indices of N, CA, C atoms per token (if they exist)
        N_atom_idx = torch.full((n_tok,), -1, dtype=torch.long, device=device)
        CA_atom_idx = torch.full((n_tok,), -1, dtype=torch.long, device=device)
        C_atom_idx = torch.full((n_tok,), -1, dtype=torch.long, device=device)

        valid_atom = ~is_virtual
        for slot, dst in ((ATOM14_N, N_atom_idx), (ATOM14_CA, CA_atom_idx), (ATOM14_C, C_atom_idx)):
            mask = (atom_in_tok == slot) & valid_atom
            if mask.any():
                dst.scatter_(0, tok_idx[mask], torch.nonzero(mask, as_tuple=False).squeeze(-1))

        has_bb = (N_atom_idx >= 0) & (CA_atom_idx >= 0) & (C_atom_idx >= 0)

        # Per-token protein/ligand status
        if is_protein_tok is not None:
            has_bb = has_bb & is_protein_tok.to(torch.bool)
        if is_ligand_tok is not None:
            has_bb = has_bb & ~is_ligand_tok.to(torch.bool)

        if not torch.any(has_bb):
            return None, None, None, None

        res_token_ids = torch.nonzero(has_bb, as_tuple=False).squeeze(-1)  # [R]

        N_idx = N_atom_idx[res_token_ids]
        CA_idx = CA_atom_idx[res_token_ids]
        C_idx = C_atom_idx[res_token_ids]

        # Gather coordinates: X_L is [D, L_atom, 3]
        N_res = X_L[:, N_idx, :]
        CA_res = X_L[:, CA_idx, :]
        C_res = X_L[:, C_idx, :]

        # Chain id per residue (for adjacency checks). Use asym_id if present,
        # else fall back to all-zero.
        if "asym_id" in f:
            res_chain = f["asym_id"][res_token_ids].long()
        else:
            res_chain = torch.zeros_like(res_token_ids)

        return N_res, CA_res, C_res, res_chain

    def forward(self, network_input: dict, network_output: dict, loss_input: dict):
        X_L = network_output["X_L"]  # [D, L_atom, 3]
        D = X_L.shape[0]
        device = X_L.device
        zero = X_L.sum() * 0.0
        empty_dict = {
            "rama_loss": torch.tensor(0.0, device=device).detach(),
            "rama_n_residues": torch.tensor(0.0, device=device).detach(),
        }

        # Build per-residue backbone atoms
        N_res, CA_res, C_res, res_chain = self._build_protein_residue_index(network_input, X_L)
        if N_res is None or N_res.shape[1] < 3:
            return self.weight * zero, empty_dict

        # phi(i) needs C(i-1), N(i), CA(i), C(i)
        # psi(i) needs N(i), CA(i), C(i), N(i+1)
        # Adjacency mask: residues i with i-1 in same chain (for phi),
        # and with i+1 in same chain (for psi).
        prev_same = res_chain[1:] == res_chain[:-1]  # [R-1] for residues 1..R-1
        next_same = prev_same  # [R-1] for residues 0..R-2

        # Compute phi for residues 1..R-1
        phi = _dihedral(
            C_res[:, :-1, :],   # C(i-1)
            N_res[:, 1:, :],    # N(i)
            CA_res[:, 1:, :],   # CA(i)
            C_res[:, 1:, :],    # C(i)
        )  # [D, R-1]

        # Compute psi for residues 0..R-2
        psi = _dihedral(
            N_res[:, :-1, :],   # N(i)
            CA_res[:, :-1, :],  # CA(i)
            C_res[:, :-1, :],   # C(i)
            N_res[:, 1:, :],    # N(i+1)
        )  # [D, R-1]

        # Align phi and psi for the SAME residue index i:
        # We have phi for i in 1..R-1 (length R-1), psi for i in 0..R-2 (length R-1).
        # The interior residues with both phi(i) and psi(i) are i in 1..R-2 (length R-2).
        # phi_interior = phi[:, :-1] would be wrong; we want phi(i) for i=1..R-2 which is phi[:, :-1].
        # Wait: phi[:, k] corresponds to residue (k+1). So phi for residue i in 1..R-2 is phi[:, 0..R-3] = phi[:, :-1].
        # psi[:, k] corresponds to residue (k). So psi for residue i in 1..R-2 is psi[:, 1..R-2] = psi[:, 1:].
        # Adjacency: need (i-1, i) same chain AND (i, i+1) same chain.
        # prev_same[k] is True iff res k+1 same chain as res k, indexed for k in 0..R-2.
        # For residue i: phi-link uses prev_same[i-1], psi-link uses prev_same[i].
        # Interior residue range: i in 1..R-2.
        #   phi-link valid: prev_same[0..R-3] = prev_same[:-1]
        #   psi-link valid: prev_same[1..R-2] = prev_same[1:]

        if phi.shape[1] < 2:
            return self.weight * zero, empty_dict

        phi_i = phi[:, :-1]  # [D, R-2]
        psi_i = psi[:, 1:]   # [D, R-2]
        link_mask = prev_same[:-1] & prev_same[1:]  # [R-2]

        if not torch.any(link_mask):
            return self.weight * zero, empty_dict

        # Build allowed-region violation per residue.
        # We use min(violation_helix, violation_beta) so that being in EITHER box gives
        # zero penalty (the union of the two boxes is "allowed").
        v_helix = self._box_violation(phi_i, psi_i, self.helix_phi, self.helix_psi)
        if self.helix_penalty_only:
            violation = v_helix
        else:
            v_beta = self._box_violation(phi_i, psi_i, self.beta_phi, self.beta_psi)
            violation = torch.minimum(v_helix, v_beta)

        # Apply the link mask
        violation = violation * link_mask.to(violation.dtype)[None, :]  # [D, R-2]

        # Sigma gate / time weight
        t = network_input.get("t", None)
        if t is None:
            sigma_weight = torch.ones(D, device=device, dtype=violation.dtype)
        else:
            t = t.to(violation.dtype)
            if math.isfinite(self.t_low_threshold):
                gate = (t < self.t_low_threshold).to(violation.dtype)
            else:
                gate = torch.ones_like(t)
            if self.time_weight:
                sigma_weight = gate / (1.0 + t)
            else:
                sigma_weight = gate

        # Reduction: mean over residues per diffusion sample, then weighted mean over D
        n_valid = link_mask.sum().clamp_min(1).to(violation.dtype)
        per_sample = violation.sum(dim=-1) / n_valid  # [D]
        loss = (sigma_weight * per_sample).sum() / (sigma_weight.sum() + 1e-8)

        # Convert to a "degree-like" scale for logging (radians -> degrees not strictly needed
        # but it gives a more intuitive number).
        loss_deg = loss * (180.0 / _PI)

        loss_dict = {
            "rama_loss": loss_deg.detach(),
            "rama_n_residues": torch.tensor(float(link_mask.sum().item()), device=device).detach(),
            "rama_violation_frac": (
                ((violation > 0).float() * link_mask[None].float()).sum()
                / (link_mask.sum() * D + 1e-8)
            ).detach(),
        }
        return self.weight * loss, loss_dict
