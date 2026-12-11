"""Collect results.json files of a sweep into a table (mean +- std over seeds).

Usage:  python aggregate.py outputs/sweep
Folder names must look like  <config>_s<seed>, e.g. fixed8_rownorm_s1.
"""
import glob, json, os, re, sys
from collections import defaultdict

import numpy as np


def main(root):
    groups = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(root, "*", "results.json"))):
        name = re.sub(r"_s\d+$", "", os.path.basename(os.path.dirname(f)))
        groups[name].append(json.load(open(f)))
    cols = ["config", "n", "params", "test_auroc", "test_auprc", "test_minrp", "epoch_s", "build_ms"]
    rows = []
    for name, rs in groups.items():
        def ms(fn):
            v = np.array([fn(r) for r in rs], float)
            return f"{v.mean():.3f}+-{v.std():.3f}" if len(v) > 1 else f"{v.mean():.3f}"
        build = [r.get("matrix_build_ms_per_batch") for r in rs]
        rows.append([name, str(len(rs)), str(rs[0]["params"]),
                     ms(lambda r: r["test"]["auroc"]), ms(lambda r: r["test"]["auprc"]),
                     ms(lambda r: r["test"]["minrp"]), f"{np.mean([r['mean_epoch_seconds'] for r in rs]):.1f}",
                     "-" if build[0] is None else f"{np.mean(build):.1f}"])
    w = [max(len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(cols)]
    print(" | ".join(c.ljust(w[i]) for i, c in enumerate(cols)))
    print("-+-".join("-" * x for x in w))
    for r in rows:
        print(" | ".join(r[i].ljust(w[i]) for i in range(len(cols))))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/sweep")
