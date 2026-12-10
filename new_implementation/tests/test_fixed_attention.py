"""Tests for fixed_attention.py with small examples you can check by hand.

Run from anywhere:   python tests/test_fixed_attention.py
(or with pytest:     pytest tests)

Example used in most tests (one patient, 3 real observations + 1 padded):

    obs index :   0     1     2     3(padding)
    time (h)  :   0     1     3     0
    variable  :   0     1     0     0
    obs_mask  :   1     1     1     0
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fixed_attention as fa  # noqa: E402

TIMES = torch.tensor([[0.0, 1.0, 3.0, 0.0]])
VARIS = torch.tensor([[0, 1, 0, 0]])
MASK = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
V = 2


def close(a, b, tol=1e-5):
    return abs(float(a) - float(b)) < tol


def test_pair_mask():
    m = fa.pair_mask(MASK)
    assert m.shape == (1, 4, 4)
    assert m[0, :3, :3].sum() == 9           # all real pairs are 1
    assert m[0, 3, :].sum() == 0             # padded row is 0
    assert m[0, :, 3].sum() == 0             # padded column is 0


def test_temporal_values():
    A = fa.temporal_proximity(TIMES, MASK, tau_hours=1.0)
    assert A.shape == (1, 4, 4)
    assert close(A[0, 0, 0], 1.0)
    assert close(A[0, 0, 1], math.exp(-1.0))     # 0.3679
    assert close(A[0, 0, 2], math.exp(-3.0))     # 0.0498
    assert close(A[0, 1, 2], math.exp(-2.0))     # 0.1353
    assert torch.allclose(A, A.transpose(1, 2))  # symmetric
    assert A[0, 3, :].abs().sum() == 0 and A[0, :, 3].abs().sum() == 0  # padding


def test_temporal_larger_tau_is_larger():
    small = fa.temporal_proximity(TIMES, MASK, 1.0)
    large = fa.temporal_proximity(TIMES, MASK, 6.0)
    assert large[0, 0, 2] > small[0, 0, 2]
    assert close(large[0, 0, 2], math.exp(-3.0 / 6.0))


def test_same_variable_basic():
    A = fa.same_variable(VARIS, MASK)
    assert close(A[0, 0, 2], 1.0) and close(A[0, 2, 0], 1.0)   # both variable 0
    assert close(A[0, 0, 1], 0.0)                              # different variables
    assert close(A[0, 1, 1], 1.0)                              # diagonal
    assert A[0, 3, :].abs().sum() == 0 and A[0, :, 3].abs().sum() == 0


def test_same_variable_causal():
    A = fa.same_variable(VARIS, MASK, times_hours=TIMES, causal=True)
    assert close(A[0, 2, 0], 1.0)   # obs 2 (t=3) may look back at obs 0 (t=0)
    assert close(A[0, 0, 2], 0.0)   # obs 0 may NOT look forward at obs 2
    assert close(A[0, 0, 0], 1.0)   # itself is allowed


def test_same_variable_with_decay():
    A = fa.same_variable(VARIS, MASK, times_hours=TIMES, tau_hours=3.0)
    assert close(A[0, 0, 2], math.exp(-1.0))  # |0-3|/3 = 1
    assert close(A[0, 0, 1], 0.0)             # different variables stay 0


def test_measurement_pattern_values():
    # window = 1h (inclusive, counts the observation itself):
    #   obs0 sees obs0, obs1       -> counts [1, 1]
    #   obs1 sees obs0, obs1       -> counts [1, 1]
    #   obs2 sees only itself      -> counts [1, 0]
    A = fa.measurement_pattern(TIMES, VARIS, MASK, num_vars=V, window_hours=1.0)
    assert A.shape == (1, 4, 4)
    assert close(A[0, 0, 1], 1.0)                 # identical patterns
    assert close(A[0, 0, 2], 1 / math.sqrt(2))    # 0.7071
    assert close(A[0, 1, 2], 1 / math.sqrt(2))
    assert close(A[0, 2, 2], 1.0)                 # diagonal
    assert torch.allclose(A, A.transpose(1, 2), atol=1e-6)
    assert A[0, 3, :].abs().sum() == 0 and A[0, :, 3].abs().sum() == 0


def test_build_shape_and_head_order():
    heads = [{"type": "temporal", "tau": 1.0},
             {"type": "same_variable", "causal": False, "tau": None},
             {"type": "pattern", "window": 1.0}]
    A = fa.build_fixed_attention(TIMES, VARIS, MASK, V, heads)
    assert A.shape == (1, 3, 4, 4)
    assert close(A[0, 0, 0, 1], math.exp(-1.0))   # head 0 = temporal
    assert close(A[0, 1, 0, 2], 1.0)              # head 1 = same variable
    assert close(A[0, 2, 0, 2], 1 / math.sqrt(2)) # head 2 = pattern


def test_row_normalize():
    heads = [{"type": "temporal", "tau": 1.0}]
    A = fa.build_fixed_attention(TIMES, VARIS, MASK, V, heads, row_normalize=True)
    sums = A[0, 0].sum(dim=-1)
    assert torch.allclose(sums[:3], torch.ones(3), atol=1e-5)  # real rows sum to 1
    assert close(sums[3], 0.0)                                  # padded row stays 0
    assert not torch.isnan(A).any()


def test_batch_independence():
    # Patient A is the example above WITHOUT padding; patient B has other data.
    tA, vA = TIMES[:, :3], VARIS[:, :3]
    mA = MASK[:, :3]
    heads = [{"type": "temporal", "tau": 2.0},
             {"type": "same_variable", "causal": True, "tau": 4.0},
             {"type": "pattern", "window": 1.5}]
    alone = fa.build_fixed_attention(tA, vA, mA, V, heads)         # (1,3,3,3)

    # Batch of two, padded to n = 5 (patient B has 5 real observations).
    times = torch.zeros(2, 5)
    varis = torch.zeros(2, 5, dtype=torch.long)
    mask = torch.zeros(2, 5)
    times[0, :3], varis[0, :3], mask[0, :3] = tA[0], vA[0], 1.0
    times[1] = torch.tensor([0.0, 0.5, 1.0, 2.0, 5.0])
    varis[1] = torch.tensor([1, 1, 0, 1, 0])
    mask[1] = 1.0
    batch = fa.build_fixed_attention(times, varis, mask, V, heads)  # (2,3,5,5)
    assert batch.shape == (2, 3, 5, 5)
    assert torch.allclose(batch[0, :, :3, :3], alone[0], atol=1e-5)
    assert batch[0, :, 3:, :].abs().sum() == 0      # patient A padding rows
    assert batch[0, :, :, 3:].abs().sum() == 0      # patient A padding columns


def test_no_learnable_parameters():
    A = fa.build_fixed_attention(TIMES, VARIS, MASK, V,
                                 [{"type": "temporal", "tau": 1.0}])
    assert not A.requires_grad


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
            passed += 1
        except NotImplementedError:
            print("TODO", name, "(function not written yet)")
        except AssertionError as e:
            print("FAIL", name, e if str(e) else "(assertion failed)")
        except Exception as e:  # noqa: BLE001
            print("ERROR", name, type(e).__name__, e)
    print(f"\n{passed}/{len(tests)} tests pass")
