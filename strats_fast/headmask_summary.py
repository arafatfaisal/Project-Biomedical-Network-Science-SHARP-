"""Head-masking summary: how much does the test score drop when one head is switched off?

Usage:  python headmask_summary.py outputs/paper fixed4_rownorm
Averages over all folders named <config>_s<seed> that contain a results.json with head_masking.
"""
import glob, json, os, re, sys

import numpy as np

from train import PRESETS


def main(root, config):
    runs = []
    for f in sorted(glob.glob(os.path.join(root, f"{config}_s*", "results.json"))):
        if re.fullmatch(rf"{re.escape(config)}_s\d+", os.path.basename(os.path.dirname(f))):
            r = json.load(open(f))
            if "head_masking" in r:
                runs.append(r)
    if not runs:
        sys.exit(f"no runs with head_masking found for {config} in {root}")
    heads = PRESETS.get(runs[0]["args"]["heads"], None)
    keys = list(runs[0]["head_masking"].keys())
    print(f"{config}: {len(runs)} runs; drop = full model minus model with that head OFF (bigger = head matters more)")
    print(f"{'head':<46} {'d_AUROC':>16} {'d_AUPRC':>16}")
    for h, key in enumerate(keys):
        d_roc = [r["test"]["auroc"] - r["head_masking"][key]["auroc"] for r in runs]
        d_pr = [r["test"]["auprc"] - r["head_masking"][key]["auprc"] for r in runs]
        label = f"{h}: {heads[h]}" if heads else key
        print(f"{label:<46} {np.mean(d_roc):+.4f}+-{np.std(d_roc):.4f} {np.mean(d_pr):+.4f}+-{np.std(d_pr):.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
