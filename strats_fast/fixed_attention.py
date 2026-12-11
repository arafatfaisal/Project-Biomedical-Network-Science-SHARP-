"""Fixed (non-learnable) attention matrices for irregular clinical time series.

FAST project: instead of learning attention from queries and keys, every head
uses a similarity matrix computed directly from the data by a fixed formula.
The matrices are built ON THE FLY for each batch (no parameters, no storage).

CONVENTIONS (shared by every function in this file)
---------------------------------------------------
B  = batch size (number of patients)
n  = padded number of observations (longest patient in the batch)
V  = number of clinical variables

times_hours : FloatTensor (B, n)  time of each observation in HOURS since admission
varis       : LongTensor  (B, n)  variable id of each observation, in [0, V)
obs_mask    : FloatTensor/IntTensor (B, n)  1 = real observation, 0 = padding

Every matrix A has shape (B, n, n). A[b, i, j] says how much observation i of
patient b attends to observation j.

PADDING RULE: if observation i or observation j is padding, A[b, i, j] = 0.
Padded positions never contribute to anything.

Memory: one (B, H, n, n) float32 tensor. For B=16, n=880, H=4 that is about
200 MB, which is fine for one batch (storing all patients would not be).
"""

import torch

_EPS = 1e-8  # avoids division by zero (for example in the cosine similarity)


def pair_mask(obs_mask):
    """(B, n) -> (B, n, n). Entry [b, i, j] is 1.0 only if observations i and j
    of patient b are both real (not padding)."""
    m = obs_mask.float()
    # column vector (B, n, 1) times row vector (B, 1, n) gives all pairs
    return m[:, :, None] * m[:, None, :]


def temporal_proximity(times_hours, obs_mask, tau_hours):
    """Head type (i): closeness in time at the time scale `tau_hours`.

    A[b, i, j] = exp(-|t_i - t_j| / tau_hours).
    Two measurements at the same time get 1; the further apart they are
    (compared with tau), the closer the value gets to 0.
    """
    dt = (times_hours[:, :, None] - times_hours[:, None, :]).abs()  # (B, n, n)
    return torch.exp(-dt / tau_hours) * pair_mask(obs_mask)


def same_variable(varis, obs_mask, times_hours=None, tau_hours=None, causal=False):
    """Head type (ii): history of the same variable.

    Base rule: A[b, i, j] = 1 if observations i and j measure the same variable.
    tau_hours (needs times_hours): multiply by exp(-|t_i - t_j| / tau_hours) so
        that recent measurements of the same variable count more.
    causal=True (needs times_hours): observation i only attends to observations
        that are not later than itself (A = 0 where t_j > t_i).
    """
    A = (varis[:, :, None] == varis[:, None, :]).float()
    if tau_hours is not None:
        dt = (times_hours[:, :, None] - times_hours[:, None, :]).abs()
        A = A * torch.exp(-dt / tau_hours)
    if causal:
        # t_j <= t_i : column index j is the 'attended' observation
        A = A * (times_hours[:, None, :] <= times_hours[:, :, None]).float()
    return A * pair_mask(obs_mask)


def measurement_pattern(times_hours, varis, obs_mask, num_vars, window_hours):
    """Head type (iii): similarity of the local measurement pattern.

    1. For every observation i, count how many observations of each variable
       were taken within +/- window_hours of it (inclusive; i itself counts).
       This gives a count vector of length num_vars per observation.
    2. A[b, i, j] = cosine similarity between the count vectors of i and j.

    It is the analogue of the WL kernel in GraFix++, which compares histograms
    of node labels around two nodes. Here the 'labels' are the variables.
    """
    pm = pair_mask(obs_mask)
    dt = (times_hours[:, :, None] - times_hours[:, None, :]).abs()
    in_window = (dt <= window_hours).float() * pm                   # (B, n, n)
    onehot = torch.nn.functional.one_hot(varis.long(), num_vars).float()
    onehot = onehot * obs_mask.float()[:, :, None]                  # (B, n, V)
    counts = in_window @ onehot                                     # (B, n, V)
    unit = counts / (counts.norm(dim=-1, keepdim=True) + _EPS)      # unit length rows
    return (unit @ unit.transpose(1, 2)) * pm                       # cosine similarity


@torch.no_grad()
def build_fixed_attention(times_hours, varis, obs_mask, num_vars, heads,
                          row_normalize=False):
    """Stack several heads into one tensor of shape (B, H, n, n).

    `heads` is a list of dicts, one per head, in this order, for example:
        [{"type": "temporal", "tau": 1.0},
         {"type": "temporal", "tau": 6.0},
         {"type": "same_variable", "causal": False, "tau": None},
         {"type": "pattern", "window": 2.0}]
    Head h of the output corresponds to heads[h].

    row_normalize=True divides every real row by its sum so that it sums to 1
    (padded rows stay all zeros). GraFix++ does NOT normalise, so keep this
    switchable and test both.
    """
    mats = []
    for spec in heads:
        kind = spec["type"]
        if kind == "temporal":
            A = temporal_proximity(times_hours, obs_mask, spec["tau"])
        elif kind == "same_variable":
            A = same_variable(varis, obs_mask, times_hours=times_hours,
                              tau_hours=spec.get("tau"),
                              causal=spec.get("causal", False))
        elif kind == "pattern":
            A = measurement_pattern(times_hours, varis, obs_mask, num_vars,
                                    spec["window"])
        elif kind == "uniform":
            # control head: every real observation attends equally to every other
            A = pair_mask(obs_mask)
        else:
            raise ValueError(f"unknown head type: {kind!r}")
        if row_normalize:
            A = A / A.sum(dim=-1, keepdim=True).clamp(min=_EPS)
        mats.append(A)
    return torch.stack(mats, dim=1)

