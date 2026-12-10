"""Tests for model.py. Run:  python tests/test_model.py   (from anywhere)"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import STraTS, count_parameters  # noqa: E402

V, D_DEMO = 6, 3
HEADS = [{"type": "temporal", "tau": 1.0},
         {"type": "temporal", "tau": 6.0},
         {"type": "same_variable", "causal": False, "tau": None},
         {"type": "pattern", "window": 2.0}]


def make_batch(B=4, n=10, seed=0, min_len=3):
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(min_len, n + 1, (B,), generator=g)
    lens[0] = n
    mask = (torch.arange(n)[None, :] < lens[:, None]).float()
    times = torch.rand(B, n, generator=g).sort(dim=1).values * 48 * mask
    values = torch.randn(B, n, generator=g) * mask
    varis = torch.randint(0, V, (B, n), generator=g) * mask.long()
    demo = torch.randn(B, D_DEMO, generator=g)
    return times, values, varis, mask, demo


def make(attention, **kw):
    torch.manual_seed(1)
    args = dict(num_vars=V, demo_dim=D_DEMO, d=16, n_layers=2, n_heads=4, attention=attention)
    if attention == "fixed":
        args["fixed_heads"] = HEADS
    args.update(kw)
    return STraTS(**args)


def both():
    return [make("learned"), make("fixed")]


def test_output_shape():
    b = make_batch()
    for m in both():
        m.eval()
        out = m(*b)
        assert out.shape == (4,) and torch.isfinite(out).all()


def test_padding_does_not_change_output():
    t, v, i, m, d = make_batch()
    pad = lambda x, val=0: torch.cat([x, torch.full((x.shape[0], 5), val, dtype=x.dtype)], 1)
    for model in both():
        model.eval()
        a = model(t, v, i, m, d)
        b = model(pad(t), pad(v), pad(i), pad(m), d)
        assert torch.allclose(a, b, atol=1e-5), (model.attention, a, b)


def test_observation_order_does_not_matter():
    t, v, i, m, d = make_batch(min_len=10)   # no padding, so we can shuffle freely
    perm = torch.randperm(t.shape[1])
    for model in both():
        model.eval()
        a = model(t, v, i, m, d)
        b = model(t[:, perm], v[:, perm], i[:, perm], m[:, perm], d)
        assert torch.allclose(a, b, atol=1e-5), model.attention


def test_batch_independence():
    b = make_batch()
    for model in both():
        model.eval()
        full = model(*b)
        single = model(*[x[1:2] for x in b])
        assert torch.allclose(full[1], single[0], atol=1e-5), model.attention


def test_fixed_has_no_query_key_and_fewer_parameters():
    learned, fixed = make("learned"), make("fixed")
    names = [n for n, _ in fixed.named_parameters()]
    assert not any(".q." in n or ".k." in n for n in names)
    assert count_parameters(fixed) < count_parameters(learned)


def test_all_parameters_receive_gradients():
    b = make_batch()
    y = torch.tensor([0.0, 1.0, 1.0, 0.0])
    for model in both():
        model.train()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(*b), y)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (model.attention, name)


def test_head_mask():
    b = make_batch()
    m = make("fixed")
    m.eval()
    base = m(*b)
    ones = m(*b, head_mask=torch.ones(len(HEADS)))
    assert torch.allclose(base, ones, atol=1e-6)               # all heads on = no change
    for h in range(len(HEADS)):
        mask = torch.ones(len(HEADS))
        mask[h] = 0
        assert not torch.allclose(base, m(*b, head_mask=mask), atol=1e-6), h   # each head matters
    try:
        make("learned")(*b, head_mask=torch.ones(4))
        raise AssertionError("learned model should reject head_mask")
    except ValueError:
        pass


def test_variable_dropout_edge_cases():
    b = make_batch()
    for model in [make("learned", var_dropout=1.0), make("fixed", var_dropout=1.0)]:
        model.train()                                          # every observation hidden
        assert torch.isfinite(model(*b)).all(), model.attention
    m = make("fixed", var_dropout=0.5)
    m.eval()
    assert torch.allclose(m(*b), m(*b))                        # off at evaluation time


def test_can_overfit_a_tiny_batch():
    t, v, i, m, d = make_batch(B=8, n=12, seed=3)
    y = torch.tensor([0., 1., 0., 1., 1., 0., 0., 1.])
    for model in both():
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        first = None
        for step in range(250):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(t, v, i, m, d), y)
            loss.backward()
            opt.step()
            first = first if first is not None else loss.item()
        assert loss.item() < 0.35 * first, (model.attention, first, loss.item())


if __name__ == "__main__":
    tests = [(k, f) for k, f in sorted(globals().items()) if k.startswith("test_")]
    ok = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
            ok += 1
        except AssertionError as e:
            print("FAIL", name, e if str(e) else "")
        except Exception as e:  # noqa: BLE001
            print("ERROR", name, type(e).__name__, e)
    print(f"\n{ok}/{len(tests)} tests pass")
