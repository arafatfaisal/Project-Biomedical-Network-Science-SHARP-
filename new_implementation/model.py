"""STraTS (supervised) with two attention modes: learned (baseline) and fixed (FAST).

One model class, one switch:

    attention="learned"  -> the original STraTS idea: attention weights are
                            learned from queries and keys (the baseline).
    attention="fixed"    -> FAST: attention weights come from fixed similarity
                            formulas (see fixed_attention.py). There are no
                            query/key matrices. Only embeddings, the value and
                            output projections, (optionally) the feed-forward
                            block, the fusion layer and the classifier are learned.

Pipeline (paper, Section 3.2):
    1. embed every (time, variable, value) triplet   -> TripletEmbedding
    2. let the triplets exchange information         -> Layer x n_layers
    3. fuse all triplets into ONE vector per patient  -> FusionAttention
    4. concatenate with the demographics vector and classify

Inputs of forward() (all padded to the same length n; B = batch size):
    times_hours (B, n) float   time in hours since admission
    values      (B, n) float   measured value (already standardised per variable)
    varis       (B, n) long    variable id in [0, num_vars)
    obs_mask    (B, n)         1 = real observation, 0 = padding
    demo        (B, demo_dim)  static features (age, gender, ...)
Output: logits (B,)  -> use BCEWithLogitsLoss; probability = sigmoid(logit).
"""

import math

import torch
from torch import nn

from fixed_attention import build_fixed_attention

NEG = -1e9  # 'minus infinity' that stays finite, so softmax never gives NaN


# --------------------------------------------------------------------------- #
# 1. Embeddings
# --------------------------------------------------------------------------- #
class CVE(nn.Module):
    """Continuous Value Embedding: turns ONE number into d numbers.

    A tiny network  x -> U * tanh(W x + b)  with one input, floor(sqrt(d))
    hidden units and d outputs (paper, Section 3.2.1). It is learned, so the
    model decides how to represent a lab value or a time, without bucketing.
    """

    def __init__(self, d):
        super().__init__()
        hidden = max(1, int(math.sqrt(d)))
        self.w = nn.Linear(1, hidden)               # W x + b
        self.u = nn.Linear(hidden, d, bias=False)   # U

    def forward(self, x):                           # (B, n) -> (B, n, d)
        return self.u(torch.tanh(self.w(x.unsqueeze(-1))))


class TripletEmbedding(nn.Module):
    """e_i = variable embedding + time embedding + value embedding."""

    def __init__(self, num_vars, d, time_scale_hours):
        super().__init__()
        self.var_emb = nn.Embedding(num_vars, d)    # lookup table, like word embeddings
        self.time_cve = CVE(d)
        self.value_cve = CVE(d)
        self.time_scale = time_scale_hours          # rescales hours to roughly [0, 1]

    def forward(self, times_hours, values, varis):
        return (self.var_emb(varis.long())
                + self.time_cve(times_hours / self.time_scale)
                + self.value_cve(values))


# --------------------------------------------------------------------------- #
# 2. Attention (two kinds) and the layer that uses it
# --------------------------------------------------------------------------- #
class LearnedAttention(nn.Module):
    """Standard multi-head self-attention (the baseline)."""

    def __init__(self, d, n_heads, attn_dropout=0.0, scale=True):
        super().__init__()
        assert d % n_heads == 0, "hid_dim must be divisible by the number of heads"
        self.h, self.dk = n_heads, d // n_heads
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.attn_dropout = attn_dropout
        self.scale = scale   # paper Eq. 1 divides by sqrt(d/h)

    def forward(self, x, obs_mask):
        B, n, d = x.shape
        split = lambda t: t.view(B, n, self.h, self.dk).transpose(1, 2)  # (B,h,n,dk)
        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        scores = q @ k.transpose(-1, -2)                                  # (B,h,n,n)
        if self.scale:
            scores = scores / math.sqrt(self.dk)
        scores = scores.masked_fill((obs_mask == 0)[:, None, None, :], NEG)  # ignore padding
        if self.training and self.attn_dropout > 0:
            # paper: attention dropout hides random positions BEFORE the softmax
            scores = scores.masked_fill(torch.rand_like(scores) < self.attn_dropout, NEG)
        out = torch.softmax(scores, dim=-1) @ v                           # (B,h,n,dk)
        return self.o(out.transpose(1, 2).reshape(B, n, d))


class FixedAttention(nn.Module):
    """Attention with PRE-DEFINED weights (no queries, no keys).

    A has shape (B, H, n, n): one fixed similarity matrix per head. Each head
    takes a weighted sum of its slice of the value vectors, the heads are
    concatenated and projected (GraFix++, Eq. 7 and 11).
    """

    def __init__(self, d):
        super().__init__()
        self.v = nn.Linear(d, d)   # value projection (split across heads)
        self.o = nn.Linear(d, d)   # output projection W^O

    def forward(self, x, A, head_mask=None):
        B, n, d = x.shape
        H = A.shape[1]
        v = self.v(x).view(B, n, H, d // H).transpose(1, 2)             # (B,H,n,dk)
        if head_mask is not None:                                       # switch heads off
            A = A * head_mask.view(1, H, 1, 1).to(A.dtype)
        out = A @ v                                                     # (B,H,n,dk)
        return self.o(out.transpose(1, 2).reshape(B, n, d))


class Layer(nn.Module):
    """attention -> add & norm -> (optional) feed-forward -> add & norm."""

    def __init__(self, d, attention, n_heads, dropout, attn_dropout, ffn, scale):
        super().__init__()
        self.fixed = attention == "fixed"
        self.attn = FixedAttention(d) if self.fixed else \
            LearnedAttention(d, n_heads, attn_dropout, scale)
        self.norm1 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.ffn = None
        if ffn:
            self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
            self.norm2 = nn.LayerNorm(d)

    def forward(self, x, obs_mask, A=None, head_mask=None):
        a = self.attn(x, A, head_mask) if self.fixed else self.attn(x, obs_mask)
        x = self.norm1(x + self.drop(a))
        if self.ffn is not None:
            x = self.norm2(x + self.drop(self.ffn(x)))
        return x


# --------------------------------------------------------------------------- #
# 3. Fusion: many triplet vectors -> one patient vector
# --------------------------------------------------------------------------- #
class FusionAttention(nn.Module):
    """Learns one weight per observation and returns the weighted average
    (paper, Eq. 4-6). Padding gets weight 0."""

    def __init__(self, d):
        super().__init__()
        self.w = nn.Linear(d, d)
        self.u = nn.Linear(d, 1, bias=False)

    def forward(self, c, obs_mask):
        a = self.u(torch.tanh(self.w(c))).squeeze(-1)        # (B, n) one score each
        a = a.masked_fill(obs_mask == 0, NEG)
        alpha = torch.softmax(a, dim=-1)                     # weights, sum to 1
        return (alpha.unsqueeze(-1) * c).sum(dim=1), alpha   # (B, d), (B, n)


# --------------------------------------------------------------------------- #
# 4. The full model
# --------------------------------------------------------------------------- #
class STraTS(nn.Module):
    def __init__(self, num_vars, demo_dim, d=64, n_layers=2, n_heads=4,
                 attention="learned", fixed_heads=None, row_normalize=False,
                 dropout=0.2, attn_dropout=0.2, var_dropout=0.0, ffn=True,
                 scale=True, time_scale_hours=48.0):
        """
        attention      "learned" (baseline) or "fixed" (FAST).
        n_heads        number of heads for learned attention.
        fixed_heads    list of head specs for fixed attention (see
                       fixed_attention.build_fixed_attention). The number of
                       heads is len(fixed_heads); d must be divisible by it.
        row_normalize  fixed attention: make every row sum to 1 or not.
        var_dropout    training only: probability of hiding ALL measurements of
                       a variable for a patient (0 = off; the paper does not
                       use it, the public repo does).
        ffn            keep the feed-forward block inside each layer.
        scale          learned attention: divide scores by sqrt(d/h) (paper Eq. 1).
        time_scale_hours  hours that map to 1.0 before the time embedding.
        """
        super().__init__()
        assert attention in ("learned", "fixed")
        if attention == "fixed":
            assert fixed_heads, "fixed attention needs fixed_heads"
            assert d % len(fixed_heads) == 0, "hid_dim must be divisible by number of fixed heads"
        self.attention, self.num_vars = attention, num_vars
        self.fixed_heads, self.row_normalize = fixed_heads, row_normalize
        self.var_dropout = var_dropout

        self.embed = TripletEmbedding(num_vars, d, time_scale_hours)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [Layer(d, attention, n_heads, dropout, attn_dropout, ffn, scale)
             for _ in range(n_layers)])
        self.fusion = FusionAttention(d)
        self.demo = nn.Sequential(nn.Linear(demo_dim, 2 * d), nn.Tanh(),
                                  nn.Linear(2 * d, d), nn.Tanh())
        self.classifier = nn.Linear(2 * d, 1)

    def forward(self, times_hours, values, varis, obs_mask, demo,
                head_mask=None, return_attention=False):
        """head_mask: tensor (H,) of 0/1, fixed attention only. A 0 switches that
        head off (used for the head-masking experiment)."""
        if head_mask is not None and self.attention != "fixed":
            raise ValueError("head_mask only works with attention='fixed'")
        obs_mask = obs_mask.float()
        B = obs_mask.shape[0]

        if self.training and self.var_dropout > 0:
            hide = (torch.rand(B, self.num_vars, device=obs_mask.device)
                    < self.var_dropout).float()                      # (B, V)
            obs_mask = obs_mask * (1 - hide.gather(1, varis.long()))  # hidden = padding

        x = self.drop(self.embed(times_hours, values, varis))        # (B, n, d)

        A = None
        if self.attention == "fixed":   # built on the fly, no parameters, no gradient
            A = build_fixed_attention(times_hours, varis, obs_mask, self.num_vars,
                                      self.fixed_heads, self.row_normalize)
        for layer in self.layers:
            x = layer(x, obs_mask, A, head_mask)

        e_T, alpha = self.fusion(x, obs_mask)                        # (B, d)
        e_d = self.demo(demo)                                        # (B, d)
        logits = self.classifier(torch.cat([e_d, e_T], dim=-1)).squeeze(-1)
        return (logits, alpha) if return_attention else logits


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
