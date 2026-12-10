"""Data loading for PhysioNet-2012 (pickle produced by the original
preprocess_physionet_2012.py: [ts, oc, train_ids, valid_ids, test_ids]).

ts columns : ts_id, minute, variable, value
oc columns : ts_id, in_hospital_mortality (and length_of_stay)

Everything is converted to per-patient numpy arrays once; `batch(idx)` pads a
list of patients into tensors. Times are in HOURS.
"""

import pickle

import numpy as np
import torch

STATIC = ["Age", "Gender", "Height", "ICUType_1", "ICUType_2", "ICUType_3", "ICUType_4"]


class ClinicalDataset:
    def __init__(self, pkl_path, train_frac=1.0, run="1o1", max_obs=880, seed=0,
                 label="in_hospital_mortality"):
        ts, oc, train_ids, valid_ids, test_ids = pickle.load(open(pkl_path, "rb"))
        ts = ts.copy()
        ts["ts_id"] = ts["ts_id"].astype(str)
        oc = oc.copy()
        oc["ts_id"] = oc["ts_id"].astype(str)
        train_ids = [str(i) for i in train_ids]
        valid_ids = [str(i) for i in valid_ids]
        test_ids = [str(i) for i in test_ids]

        # --- subsample train/valid like the reference code ("run" = "k" of "n")
        if train_frac < 1.0:
            k, total = [int(x) for x in str(run).split("o")]
            def sub(ids):
                num = int(np.ceil(train_frac * len(ids)))
                start = int(np.linspace(0, len(ids) - num, total)[k - 1])
                return ids[start:start + num]
            train_ids, valid_ids = sub(train_ids), sub(valid_ids)

        # --- split time series into static (demographics) and dynamic variables
        static_rows = ts[ts["variable"].isin(STATIC)]
        ts = ts[~ts["variable"].isin(STATIC)]
        ts = ts[ts["ts_id"].isin(set(train_ids + valid_ids + test_ids))]
        train_vars = sorted(ts[ts["ts_id"].isin(set(train_ids))]["variable"].unique())
        ts = ts[ts["variable"].isin(train_vars)]
        self.variables = train_vars
        self.num_vars = len(train_vars)
        vmap = {v: i for i, v in enumerate(train_vars)}

        # --- trim long stays (seeded shuffle, keep first max_obs)
        ts = ts.sample(frac=1.0, random_state=seed).groupby("ts_id").head(max_obs)

        # --- per-variable z-score with TRAIN statistics only
        tr = ts[ts["ts_id"].isin(set(train_ids))].groupby("variable")["value"]
        mean, std = tr.mean(), tr.std().replace(0, 1).fillna(1)
        ts = ts.assign(value=(ts["value"] - ts["variable"].map(mean)) / ts["variable"].map(std))
        ts = ts.assign(vid=ts["variable"].map(vmap), hours=ts["minute"] / 60.0)

        # --- static features
        wide = static_rows.pivot_table(index="ts_id", columns="variable", values="value", aggfunc="first")
        for c in STATIC:
            if c not in wide.columns:
                wide[c] = np.nan
        wide = wide[STATIC]
        wide["Gender_missing"] = wide["Gender"].isna().astype(float)
        wide["Height_missing"] = wide["Height"].isna().astype(float)
        trw = wide.loc[wide.index.isin(set(train_ids))]
        for c in ["Gender", "Height"]:
            wide[c] = wide[c].fillna(trw[c].mean())
        wide = wide.fillna(0.0)
        trw = wide.loc[wide.index.isin(set(train_ids))]
        dm, ds = trw.mean(), trw.std().replace(0, 1).fillna(1)
        wide = (wide - dm) / ds
        self.demo_dim = wide.shape[1]

        # --- per-patient arrays
        groups = {k: g for k, g in ts.groupby("ts_id")}
        oc = oc.set_index("ts_id")
        self.items = {}
        for pid in train_ids + valid_ids + test_ids:
            g = groups.get(pid)
            if g is None or len(g) == 0:
                t = np.zeros(1, np.float32); v = np.zeros(1, np.float32); vi = np.zeros(1, np.int64)
                m_len = 0
            else:
                g = g.sort_values("hours", kind="stable")
                t = g["hours"].to_numpy(np.float32)
                v = g["value"].to_numpy(np.float32)
                vi = g["vid"].to_numpy(np.int64)
                m_len = len(g)
            d = wide.loc[pid].to_numpy(np.float32) if pid in wide.index else np.zeros(self.demo_dim, np.float32)
            self.items[pid] = (t, v, vi, m_len, d, float(oc.loc[pid, label]))
        self.splits = {"train": train_ids, "valid": valid_ids, "test": test_ids}
        n_pos = sum(self.items[i][5] for i in train_ids)
        self.pos_weight = (len(train_ids) - n_pos) / max(n_pos, 1)

    def labels(self, split):
        return np.array([self.items[i][5] for i in self.splits[split]])

    def batch(self, pids, device="cpu"):
        n = max(max(self.items[p][3] for p in pids), 1)
        B = len(pids)
        times = np.zeros((B, n), np.float32); vals = np.zeros((B, n), np.float32)
        varis = np.zeros((B, n), np.int64); mask = np.zeros((B, n), np.float32)
        demo = np.zeros((B, self.demo_dim), np.float32); y = np.zeros(B, np.float32)
        for b, p in enumerate(pids):
            t, v, vi, m, d, lab = self.items[p]
            times[b, :m] = t[:m]; vals[b, :m] = v[:m]; varis[b, :m] = vi[:m]; mask[b, :m] = 1
            demo[b] = d; y[b] = lab
        out = dict(times_hours=times, values=vals, varis=varis, obs_mask=mask, demo=demo, labels=y)
        return {k: torch.from_numpy(a).to(device) for k, a in out.items()}

    def iter_batches(self, split, batch_size, shuffle=False, rng=None, device="cpu"):
        ids = list(self.splits[split])
        if shuffle:
            (rng or np.random).shuffle(ids)
        else:  # sort by length so padding is small at evaluation time
            ids.sort(key=lambda p: self.items[p][3])
        for i in range(0, len(ids), batch_size):
            yield ids[i:i + batch_size], self.batch(ids[i:i + batch_size], device)
