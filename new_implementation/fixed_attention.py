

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
        else:
            raise ValueError(f"unknown head type: {kind!r}")
        if row_normalize:
            A = A / A.sum(dim=-1, keepdim=True).clamp(min=_EPS)
        mats.append(A)
    return torch.stack(mats, dim=1)
