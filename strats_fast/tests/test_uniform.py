import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from fixed_attention import build_fixed_attention


def test_uniform_head_is_flat_and_row_normalizes_to_mean():
    t = torch.tensor([[0.0, 1.0, 2.0, 0.0]]); v = torch.tensor([[0, 1, 0, 0]])
    m = torch.tensor([[1.0, 1.0, 1.0, 0.0]])          # last position is padding
    A = build_fixed_attention(t, v, m, 2, [{"type": "uniform"}])
    assert A.shape == (1, 1, 4, 4)
    assert (A[0, 0, :3, :3] == 1).all() and A[0, 0, 3].sum() == 0 and A[0, 0, :, 3].sum() == 0
    An = build_fixed_attention(t, v, m, 2, [{"type": "uniform"}], row_normalize=True)
    assert torch.allclose(An[0, 0, :3, :3], torch.full((3, 3), 1 / 3))
