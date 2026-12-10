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
Padded positions must never contribute to anything.

Your job: replace every `raise NotImplementedError` with your own code.
Run the tests after each function:   python tests/test_fixed_attention.py
Use only torch operations (broadcasting, comparisons, matmul). No loops over
patients or over observations - the whole batch must be handled with tensor ops.
"""

import torch


def pair_mask(obs_mask):
    """(B, n) -> (B, n, n) float tensor.

    Entry [b, i, j] is 1.0 if observation i AND observation j of patient b are
    real (not padding), otherwise 0.0.

    Hint (in words): you need every pairwise product of the mask with itself.
    Broadcasting a column vector against a row vector gives all pairs.
    """
    raise NotImplementedError


def temporal_proximity(times_hours, obs_mask, tau_hours):
    """Head type (i): closeness in time at a chosen time scale.

    A[b, i, j] = exp(-|t_i - t_j| / tau_hours), then apply the padding rule.

    Properties your result must have: values in [0, 1], diagonal = 1 for real
    observations, symmetric, and a larger tau_hours gives larger values.

    Hint (in words): build all pairwise time differences by broadcasting, take
    the absolute value, scale, exponentiate, multiply by the pair mask.
    """
    raise NotImplementedError


def same_variable(varis, obs_mask, times_hours=None, tau_hours=None, causal=False):
    """Head type (ii): history of the same variable.

    Base rule: A[b, i, j] = 1 if varis[b, i] == varis[b, j], else 0.

    Options:
      * tau_hours given (and times_hours): multiply by exp(-|t_i - t_j| / tau_hours),
        so recent measurements of the same variable count more.
      * causal=True: observation i may only attend to observations that are not
        later than itself: A[b, i, j] = 0 whenever t_j > t_i. Equal times are
        allowed. (Needs times_hours.)

    Then apply the padding rule. The diagonal is 1 for real observations.
    """
    raise NotImplementedError


def measurement_pattern(times_hours, varis, obs_mask, num_vars, window_hours):
    """Head type (iii): similarity of the local measurement pattern.

    Step 1. For every observation i, build a count vector h_i of length num_vars:
            h_i[v] = number of real observations of variable v with
                     |t_j - t_i| <= window_hours      (window is INCLUSIVE and
                     observation i itself is counted).
    Step 2. A[b, i, j] = cosine similarity of h_i and h_j
                       = (h_i . h_j) / (|h_i| * |h_j|)
            (use a small epsilon so you never divide by zero).
    Then apply the padding rule.

    This is the analogue of the WL kernel in GraFix++: it compares histograms of
    the 'labels' (here: which variables were measured) around two nodes.

    Hint (in words): Step 1 is a (B, n, n) 'is j inside the window of i' mask
    multiplied with a (B, n, V) one-hot encoding of the variables - one batched
    matrix product. Step 2 is another batched matrix product of normalised rows.
    """
    raise NotImplementedError


def build_fixed_attention(times_hours, varis, obs_mask, num_vars, heads,
                          row_normalize=False):
    """Stack several heads into one tensor of shape (B, H, n, n).

    `heads` is a list of dicts, one per head, in this order, for example:
        [{"type": "temporal", "tau": 1.0},
         {"type": "temporal", "tau": 6.0},
         {"type": "same_variable", "causal": False, "tau": None},
         {"type": "pattern", "window": 2.0}]
    Head h of the output must correspond to heads[h].

    row_normalize=True: divide every real row by its sum, so each real row sums
    to 1 (rows that are padding stay all zeros). GraFix++ does NOT normalise;
    make this switchable so you can test both.
    """
    raise NotImplementedError
