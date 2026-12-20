"""
Relation-specific non-linear depth term of the variant depth_stats_mlp (E15 H4,
docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md 7.2):

    pair(h, r, t) = w_r . phi([z_h, z_t, z_h - z_t]) * keep_h * keep_t,    phi(x) = ReLU(W2 ReLU(W1 x + b1) + b2)

z: the standardised depth statistics of an entity (k numbers); keep: the entity has an image and its depth is not
dropped (the mask of the depth-statistics term, core/fusion/geometry_guided_fusion.py step 4). phi is shared, w_r
is one vector per relation, zero at init, so the variant starts as depth_stats_only. The score of the model is
TransE + pair (the distance used by the loss is TransE distance - pair).

The term depends on the pair (head, tail), so it cannot be folded into the entity table. The first layer is linear,
so it splits into a head part and a tail part computed once per entity:
    W1 [z_h, z_t, z_h - z_t] + b1 = (W1a + W1c) z_h + b1  +  (W1b - W1c) z_t  =  P(z_h) + Q(z_t)
and a block of B queries x C candidates only needs P + Q broadcast to [B, C, hidden], then the second layer.
"""
import torch
import torch.nn as nn


class DepthPairScorer(nn.Module):
    def __init__(self, k, num_relations, hidden=64):
        super().__init__()
        self.k, self.hidden = int(k), int(hidden)
        self.lin1 = nn.Linear(3 * self.k, self.hidden)
        self.lin2 = nn.Linear(self.hidden, self.hidden)
        self.w = nn.Embedding(num_relations, self.hidden)
        nn.init.zeros_(self.w.weight)

    def entity_parts(self, z):
        """(P, Q) [N, hidden]: the first-layer contribution of z as a head (with the bias) and as a tail."""
        k, W = self.k, self.lin1.weight
        P = z @ (W[:, :k] + W[:, 2 * k:]).T + self.lin1.bias
        Q = z @ (W[:, k:2 * k] - W[:, 2 * k:]).T
        return P, Q

    def phi(self, pre):
        """phi from the first-layer pre-activation P(z_h) + Q(z_t), [..., hidden]."""
        return torch.relu(self.lin2(torch.relu(pre)))

    def aligned(self, p_h, q_t, w, keep):
        """[B] pair term of aligned pairs: p_h, q_t, w [B, hidden], keep [B] float (keep_h * keep_t)."""
        return (self.phi(p_h + q_t) * w).sum(-1) * keep

    def block(self, q_part, c_part, w, q_keep, c_keep):
        """[B, C] pair term of B queries against C candidates. q_part [B, hidden] is the known entity's part (P for a
        tail query, Q for a head query), c_part [C, hidden] the candidates' other part, w [B, hidden], q_keep [B],
        c_keep [C] floats."""
        s = (self.phi(q_part[:, None, :] + c_part[None, :, :]) * w[:, None, :]).sum(-1)
        return s * q_keep[:, None] * c_keep[None, :]
