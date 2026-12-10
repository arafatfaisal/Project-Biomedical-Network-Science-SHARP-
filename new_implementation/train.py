"""Training / evaluation script for own supervised STraTS and FAST (fixed attention).

Example (learned baseline):
  python train.py --data ../STraTS/data/processed/physionet_2012.pkl --attention learned
Example (FAST, fixed heads):
  python train.py --data ../STraTS/data/processed/physionet_2012.pkl --attention fixed --heads default4
"""

import argparse
import copy
import json
import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

from data import ClinicalDataset
from fixed_attention import build_fixed_attention
from metrics import evaluate
from model import STraTS, count_parameters

PRESETS = {
    "default4": [
        {"type": "temporal", "tau": 1.0},
        {"type": "temporal", "tau": 6.0},
        {"type": "same_variable", "causal": False, "tau": None},
        {"type": "pattern", "window": 2.0},
    ],
    "default8": [
        {"type": "temporal", "tau": 0.5},
        {"type": "temporal", "tau": 2.0},
        {"type": "temporal", "tau": 8.0},
        {"type": "temporal", "tau": 24.0},
        {"type": "same_variable", "causal": False, "tau": None},
        {"type": "same_variable", "causal": False, "tau": 6.0},
        {"type": "pattern", "window": 1.0},
        {"type": "pattern", "window": 4.0},
    ],
}


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out_dir", default="outputs/run")
    p.add_argument("--attention", choices=["learned", "fixed"], default="fixed")
    p.add_argument("--heads", default="default4", help="preset name (default4|default8)")
    p.add_argument("--heads_file", default=None, help="JSON file with a list of head specs")
    p.add_argument("--row_normalize", type=int, default=0)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--n_heads", type=int, default=4, help="learned attention only")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--attn_dropout", type=float, default=0.2)
    p.add_argument("--var_dropout", type=float, default=0.0)
    p.add_argument("--no_ffn", action="store_true")
    p.add_argument("--time_scale_hours", type=float, default=48.0)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=0.3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--train_frac", type=float, default=1.0)
    p.add_argument("--run", default="1o1", help="e.g. 3o10 = split 3 of 10")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_obs", type=int, default=880)
    p.add_argument("--pos_weight", choices=["auto", "none"], default="auto")
    p.add_argument("--device", default="auto")
    p.add_argument("--head_masking", type=int, default=1, help="fixed mode: evaluate with each head off")
    return p.parse_args(argv)


def log(path, msg):
    line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


@torch.no_grad()
def predict(model, ds, split, batch_size, device, head_mask=None):
    model.eval()
    ids_all, probs = [], []
    for ids, b in ds.iter_batches(split, batch_size, shuffle=False, device=device):
        logits = model(b["times_hours"], b["values"], b["varis"], b["obs_mask"], b["demo"],
                       head_mask=head_mask)
        ids_all += ids
        probs += torch.sigmoid(logits).cpu().tolist()
    lab = dict(zip(ids_all, probs))
    order = ds.splits[split]
    return ds.labels(split), np.array([lab[i] for i in order])


def main(argv=None):
    a = get_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    logf = os.path.join(a.out_dir, "log.txt")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if a.device == "auto" else a.device))
    log(logf, f"args: {vars(a)}")

    ds = ClinicalDataset(a.data, a.train_frac, a.run, a.max_obs, a.seed)
    log(logf, f"patients train/valid/test = {len(ds.splits['train'])}/{len(ds.splits['valid'])}/"
              f"{len(ds.splits['test'])}, variables={ds.num_vars}, demo_dim={ds.demo_dim}, "
              f"pos_weight={ds.pos_weight:.2f}")

    heads = None
    if a.attention == "fixed":
        heads = json.load(open(a.heads_file)) if a.heads_file else PRESETS[a.heads]
    model = STraTS(ds.num_vars, ds.demo_dim, d=a.d, n_layers=a.layers, n_heads=a.n_heads,
                   attention=a.attention, fixed_heads=heads, row_normalize=bool(a.row_normalize),
                   dropout=a.dropout, attn_dropout=a.attn_dropout, var_dropout=a.var_dropout,
                   ffn=not a.no_ffn, time_scale_hours=a.time_scale_hours).to(device)
    n_params = count_parameters(model)
    log(logf, f"parameters: {n_params}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    pw = torch.tensor(ds.pos_weight if a.pos_weight == "auto" else 1.0, device=device)
    rng = np.random.RandomState(a.seed)

    best, best_state, best_epoch, bad = -1, None, -1, 0
    epoch_times = []
    t_start = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time(); tot, cnt = 0.0, 0
        for _, b in ds.iter_batches("train", a.batch_size, shuffle=True, rng=rng, device=device):
            logits = model(b["times_hours"], b["values"], b["varis"], b["obs_mask"], b["demo"])
            loss = F.binary_cross_entropy_with_logits(logits, b["labels"], pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            tot += loss.item() * len(b["labels"]); cnt += len(b["labels"])
        epoch_times.append(time.time() - t0)
        y, p = predict(model, ds, "valid", 128, device)
        m = evaluate(y, p)
        score = m["auroc"] + m["auprc"]
        log(logf, f"epoch {ep} loss {tot / cnt:.4f} val auroc {m['auroc']:.4f} auprc {m['auprc']:.4f} "
                  f"minrp {m['minrp']:.4f} time {epoch_times[-1]:.1f}s")
        if score > best:
            best, best_epoch, bad = score, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= a.patience:
                log(logf, "early stopping")
                break
    train_time = time.time() - t_start

    model.load_state_dict(best_state)
    res = {"args": vars(a), "params": n_params, "best_epoch": best_epoch,
           "epochs_run": len(epoch_times), "mean_epoch_seconds": float(np.mean(epoch_times)),
           "total_train_seconds": train_time}
    for split in ("valid", "test"):
        y, p = predict(model, ds, split, 128, device)
        res[split] = evaluate(y, p)
        log(logf, f"best-model {split}: {res[split]}")

    if a.attention == "fixed":
        # cost of building the fixed matrices (no parameters): measured on 20 train batches
        times = []
        for k, (_, b) in enumerate(ds.iter_batches("train", a.batch_size, shuffle=False, device=device)):
            if k >= 20:
                break
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.time()
            build_fixed_attention(b["times_hours"], b["varis"], b["obs_mask"], ds.num_vars,
                                  heads, bool(a.row_normalize))
            if device.type == "cuda": torch.cuda.synchronize()
            times.append(time.time() - t0)
        res["matrix_build_ms_per_batch"] = 1000 * float(np.mean(times))
        log(logf, f"matrix build: {res['matrix_build_ms_per_batch']:.1f} ms/batch")

        if a.head_masking:
            res["head_masking"] = {}
            for h in range(len(heads)):
                hm = torch.ones(len(heads), device=device); hm[h] = 0
                y, p = predict(model, ds, "test", 128, device, head_mask=hm)
                res["head_masking"][f"off_head_{h}_{heads[h]['type']}"] = evaluate(y, p)
                log(logf, f"test with head {h} {heads[h]} off: {res['head_masking'][list(res['head_masking'])[-1]]}")

    json.dump(res, open(os.path.join(a.out_dir, "results.json"), "w"), indent=2)
    return res


if __name__ == "__main__":
    main()
