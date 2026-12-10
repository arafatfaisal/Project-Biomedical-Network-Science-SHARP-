"""Writes a small synthetic pickle in the same format as physionet_2012.pkl.
Signal: patients whose 'Lactate' values trend upward die more often."""
import pickle
import numpy as np
import pandas as pd


def make(path, n=300, seed=0):
    rng = np.random.RandomState(seed)
    vars_ = ["HR", "Lactate", "Temp", "Na"]
    rows, oc = [], []
    for i in range(n):
        pid = str(100000 + i)
        y = int(rng.rand() < 0.3)
        k = rng.randint(15, 60)
        t = np.sort(rng.uniform(0, 48 * 60, k))
        for tt in t:
            v = rng.choice(vars_)
            val = rng.randn() * 0.5 + {"HR": 80, "Lactate": 2, "Temp": 37, "Na": 140}[v]
            if v == "Lactate":
                val += y * 3 * tt / (48 * 60)
            rows.append((pid, tt, v, val))
        rows += [(pid, 0.0, "Age", rng.randint(30, 90)), (pid, 0.0, "Gender", rng.randint(0, 2)),
                 (pid, 0.0, "Height", rng.normal(170, 10)), (pid, 0.0, f"ICUType_{rng.randint(1, 5)}", 1)]
        oc.append((pid, 48.0, y))
    ts = pd.DataFrame(rows, columns=["ts_id", "minute", "variable", "value"])
    oc = pd.DataFrame(oc, columns=["ts_id", "length_of_stay", "in_hospital_mortality"])
    ids = list(oc["ts_id"])
    a, b = int(.7 * n), int(.85 * n)
    pickle.dump([ts, oc, ids[:a], ids[a:b], ids[b:]], open(path, "wb"))
