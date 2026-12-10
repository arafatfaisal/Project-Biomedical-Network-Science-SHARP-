import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from make_synthetic import make
from data import ClinicalDataset
from metrics import evaluate
import train


def _pkl(tmp):
    p = os.path.join(tmp, "s.pkl"); make(p); return p


def test_data_shapes_and_padding():
    with tempfile.TemporaryDirectory() as t:
        ds = ClinicalDataset(_pkl(t))
        assert ds.num_vars == 4 and ds.demo_dim == 9
        ids, b = next(ds.iter_batches("train", 8, shuffle=False))
        B, n = b["values"].shape
        assert b["obs_mask"].shape == (B, n) and b["demo"].shape == (B, 9)
        assert (b["values"] * (1 - b["obs_mask"])).abs().sum() == 0   # padding is zero
        assert (b["times_hours"] <= 48.0 + 1e-4).all()
        # times sorted inside each patient
        for r in range(B):
            m = int(b["obs_mask"][r].sum()); tt = b["times_hours"][r, :m].numpy()
            assert (np.diff(tt) >= 0).all()
        # train z-scores: mean ~ 0
        vals = np.concatenate([ds.items[p][1] for p in ds.splits["train"]])
        assert abs(vals.mean()) < 0.2


def test_metrics_perfect_and_random():
    y = np.array([0, 0, 1, 1]); assert evaluate(y, [.1, .2, .8, .9]) == {"auroc": 1.0, "auprc": 1.0, "minrp": 1.0}
    assert np.isnan(evaluate([0, 0], [.1, .2])["auroc"])


def _run(attn, tmp):
    return train.main(["--data", _pkl(tmp), "--out_dir", os.path.join(tmp, "o"), "--attention", attn,
                       "--epochs", "12", "--patience", "12", "--batch_size", "32", "--lr", "2e-3",
                       "--d", "32", "--device", "cpu"])


def test_end_to_end_learned():
    with tempfile.TemporaryDirectory() as t:
        r = _run("learned", t)
        assert r["test"]["auroc"] > 0.7, r["test"]


def test_end_to_end_fixed():
    with tempfile.TemporaryDirectory() as t:
        r = _run("fixed", t)
        assert r["test"]["auroc"] > 0.7, r["test"]
        assert len(r["head_masking"]) == 4 and r["matrix_build_ms_per_batch"] > 0
